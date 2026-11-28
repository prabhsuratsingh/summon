"""The deploy state machine (PLAN.md 3.2), independent of any UI.

    CREATING -> PULLING_IMAGE -> CONNECTING -> DOWNLOADING -> LOADING -> READY
                     \\______________ DeployError (any step) ______________/

Each step is its own method, so the wizard can retry from the right place: a host that
fails before the engine starts is worth swapping for another machine; a model that
does not fit is not. Every transition is written to the local DB.
"""

import re
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import httpx

from summon.core import db
from summon.core.errors import ServiceError, SummonError
from summon.deploy import health, remote
from summon.deploy.download import DownloadTracker
from summon.deploy.remote import SshTarget, Tunnel
from summon.engines.base import (
    EXIT_FILE,
    HEARTBEAT_COMMAND,
    LOG_FILE,
    PHASES,
    WATCHDOG_STATUS,
    DeploySpec,
    Engine,
    Phase,
)
from summon.providers.vast.client import InstanceFailedError, VastClient
from summon.providers.vast.models import Instance, Offer

ProgressFn = Callable[[Phase, str], None]
WarnFn = Callable[[str], None]

_EXIT_MARK = "__SUMMON_EXIT__="
_LOG_MARK = "__SUMMON_LOG__"
_BYTES_MARK = "__SUMMON_BYTES__="


def status_command(download_dir: str | None = None) -> str:
    """One SSH round trip: heartbeat, log tail, log/exit markers and the bytes downloaded."""
    command = (
        f"{HEARTBEAT_COMMAND} 2>/dev/null; "  # keeps the on-instance watchdog quiet while we wait
        f"tail -n 80 {LOG_FILE} 2>/dev/null; "
        # A progress bar ends without a newline; without this echo the marker below is
        # glued to it (seen live: vLLM's FP4 AutoTuner -> "engine never started").
        "echo; "
        f"[ -f {LOG_FILE} ] && echo {_LOG_MARK}; "
        f'echo "{_EXIT_MARK}$(cat {EXIT_FILE} 2>/dev/null)"'
    )
    if download_dir:
        # bytes on disk, not apparent size: Ollama preallocates its partial files
        command += f'; echo "{_BYTES_MARK}$(du -s -B1 {download_dir} 2>/dev/null | cut -f1)"'
    return command


STATUS_COMMAND = status_command()


@dataclass(frozen=True)
class Timeouts:
    image_s: float = 25 * 60  # pull + start the engine image (10 GB for vLLM)
    no_start_s: float = 10 * 60  # host shows no container status or message at all
    ssh_s: float = 4 * 60  # SSH accepting connections after "running"
    engine_start_s: float = 4 * 60  # engine log appearing after SSH works
    engine_s: float = 45 * 60  # download + load, counted from the last download progress
    download_stall_s: float = 10 * 60  # no download progress for this long = stalled
    slow_download_s: float = 45 * 60  # warn once when the time left is above this
    poll_s: float = 5.0

    @classmethod
    def from_settings(cls, download_stall_minutes: int, max_download_minutes: int) -> "Timeouts":
        """0 in either setting turns that check off."""
        return cls(
            download_stall_s=download_stall_minutes * 60 or float("inf"),
            slow_download_s=max_download_minutes * 60 or float("inf"),
        )


class DeployError(SummonError):
    def __init__(
        self,
        message: str,
        hint: str | None = None,
        *,
        phase: Phase,
        log_tail: str = "",
        host_problem: bool = False,
        resumable: bool = False,
    ) -> None:
        super().__init__(message, hint)
        self.phase = phase
        self.log_tail = log_tail
        self.host_problem = host_problem  # retrying on another machine may help
        self.resumable = resumable  # keeping on waiting is possible (Orchestrator.resume)


@dataclass
class EngineStatus:
    log: str  # last lines, progress bars collapsed to their latest state
    log_exists: bool
    exit_code: int | None
    downloaded: int | None = None  # bytes in the engine's download folder

    @property
    def last_line(self) -> str:
        lines = [ln for ln in self.log.splitlines() if ln.strip()]
        return lines[-1].strip() if lines else ""


def parse_status(stdout: str) -> EngineStatus:
    lines: list[str] = []
    exit_code: int | None = None
    downloaded: int | None = None
    log_exists = False
    for raw in stdout.splitlines():
        # Markers are matched where they start, not only at the line start: a log line
        # without a trailing newline (a progress bar) can have one glued to its end.
        for mark in (_EXIT_MARK, _BYTES_MARK, _LOG_MARK):
            at = raw.find(mark)
            if at > 0:
                if raw[:at].strip():
                    lines.append(raw[:at].rsplit("\r", 1)[-1])
                raw = raw[at:]
                break
        if raw.startswith(_EXIT_MARK):
            value = raw[len(_EXIT_MARK) :].strip()
            exit_code = int(value) if value.lstrip("-").isdigit() else None
        elif raw.startswith(_BYTES_MARK):
            value = raw[len(_BYTES_MARK) :].strip()
            downloaded = int(value) if value.isdigit() else None
        elif raw.strip() == _LOG_MARK:
            log_exists = True
        else:
            # tqdm redraws with \r; keep only the latest state of the bar
            lines.append(raw.rsplit("\r", 1)[-1])
    return EngineStatus("\n".join(lines), log_exists, exit_code, downloaded)


def watchdog_status(target: SshTarget, ssh_run: Callable[..., object] = remote.run) -> str:
    """ "armed <minutes>", "no-key", or "" if unknown (disabled, or not started yet)."""
    result = ssh_run(target, f"cat {WATCHDOG_STATUS} 2>/dev/null", timeout=20)
    if getattr(result, "returncode", 1) != 0:
        return ""
    return str(getattr(result, "stdout", "")).strip()


def new_name(repo_id: str) -> str:
    """``qwen2.5-0.5b-instruct-3f9a`` from ``Qwen/Qwen2.5-0.5B-Instruct``."""
    base = re.sub(r"[^a-z0-9.]+", "-", repo_id.rsplit("/", 1)[-1].lower()).strip("-.")[:28]
    while True:
        name = f"{base or 'model'}-{secrets.token_hex(2)}"
        if not db.name_taken(name):
            return name


def new_api_key() -> str:
    return secrets.token_urlsafe(32)


@dataclass
class Running:
    deployment: db.Deployment
    target: SshTarget
    tunnel: Tunnel


class Orchestrator:
    def __init__(
        self,
        client: VastClient,
        engine: Engine,
        *,
        key_path: Path | None,
        progress: ProgressFn | None = None,
        warn: WarnFn | None = None,
        http: httpx.Client | None = None,
        ssh_run: Callable[..., object] = remote.run,
        tunnel_factory: Callable[[SshTarget, int], Tunnel] = Tunnel,
        sleep: Callable[[float], None] = time.sleep,
        interruptible: bool = False,
        clock: Callable[[], float] = time.monotonic,
        timeouts: Timeouts | None = None,
    ) -> None:
        self.client = client
        self.engine = engine
        self.key_path = key_path
        self.progress = progress or (lambda phase, detail: None)
        self.warn = warn or (lambda message: None)
        self.target: SshTarget | None = None  # set once SSH works; used by resume()
        self.http = http or httpx.Client(timeout=10.0)
        self.ssh_run = ssh_run
        self.tunnel_factory = tunnel_factory
        self.sleep = sleep
        self.clock = clock
        self.t = timeouts or Timeouts()
        self.interruptible = interruptible  # rent at a bid price

    # ----------------------------------------------------------------------- steps

    def create(self, dep: db.Deployment, spec: DeploySpec, offer: Offer, disk_gib: float) -> int:
        """Rent ``offer`` for ``dep``. Billing starts when this returns."""
        self._phase(dep, Phase.CREATING, f"{offer.gpu_label} in {offer.country or '?'}")
        instance_id = self.client.create_instance(
            offer.id,
            image=self.engine.image,
            disk_gib=disk_gib,
            label=dep.label,
            onstart=self.engine.onstart(spec),
            runtype="ssh_direct",
            bid_price=offer.bid_price() if self.interruptible else None,
        )
        db.update(
            dep,
            instance_id=instance_id,
            offer_id=offer.id,
            machine_id=offer.machine_id,
            gpu_name=offer.gpu_label,
            dph=offer.bid_dph_total() if self.interruptible else offer.dph_total,
            interruptible=self.interruptible,
            storage_dph=offer.storage_dph(disk_gib),
        )
        return instance_id

    def wait_instance(self, dep: db.Deployment) -> Instance:
        assert dep.instance_id is not None
        self._phase(dep, Phase.PULLING_IMAGE, "waiting for the host")
        started = self.clock()

        def update(inst: Instance) -> None:
            msg = (inst.status_msg or inst.status).strip().splitlines()
            self.progress(Phase.PULLING_IMAGE, msg[-1][:120] if msg else inst.status)
            # Seen live (interruptible RTX 4060): scheduled, but no container status and no
            # message for 25 minutes, while billing. A host pulling an image says so.
            silent = inst.actual_status is None and not (inst.status_msg or "").strip()
            if silent and self.clock() - started > self.t.no_start_s:
                raise DeployError(
                    f"The host has not started the instance after "
                    f"{int(self.t.no_start_s // 60)} minutes",
                    hint="No status from the machine at all; another one usually works.",
                    phase=Phase.PULLING_IMAGE,
                    host_problem=True,
                )

        try:
            return self.client.wait_until(
                dep.instance_id,
                lambda i: i.is_running and bool(i.ssh_endpoints),
                timeout_s=self.t.image_s,
                poll_s=self.t.poll_s,
                on_update=update,
                sleep=self.sleep,
            )
        except InstanceFailedError as exc:
            raise DeployError(
                exc.message, exc.hint, phase=Phase.PULLING_IMAGE, host_problem=True
            ) from exc
        except ServiceError as exc:
            raise DeployError(
                f"The instance did not start: {exc.message}",
                exc.hint,
                phase=Phase.PULLING_IMAGE,
                host_problem=True,
            ) from exc

    def connect(self, dep: db.Deployment, inst: Instance) -> SshTarget:
        """First SSH route that accepts a command (direct before Vast's proxy)."""
        self._phase(dep, Phase.CONNECTING, "waiting for SSH")
        targets = remote.targets_for(inst.ssh_endpoints, inst.id, self.key_path)
        deadline = self.clock() + self.t.ssh_s
        attempt = 0
        while True:
            attempt += 1
            target, last_error = remote.first_reachable(targets, self.ssh_run)
            if target is not None:
                self.target = target
                return target
            self.progress(Phase.CONNECTING, f"attempt {attempt}: {last_error or 'no answer'}")
            if self.clock() > deadline:
                raise DeployError(
                    "Could not SSH into the instance",
                    hint=last_error
                    or "Check that your SSH key is registered (`summon init --check`).",
                    phase=Phase.CONNECTING,
                    host_problem=True,
                )
            self.sleep(self.t.poll_s)

    def wait_engine(self, dep: db.Deployment, target: SshTarget, spec: DeploySpec) -> Tunnel:
        """Follow the engine log until the API answers through the tunnel."""
        resuming = dep.status in (Phase.DOWNLOADING.value, Phase.LOADING.value)
        phase = Phase(dep.status) if resuming else Phase.DOWNLOADING
        self._phase(dep, phase, "checking the engine" if resuming else "starting the engine")
        started = self.clock()
        tunnel: Tunnel | None = None
        status = EngineStatus("", False, None)
        ssh_failures = 0
        download = DownloadTracker(spec.download_bytes, self.t.download_stall_s)
        command = status_command(self.engine.download_dir)
        warned_slow = False
        log_seen = False  # once the engine has logged, it has started
        try:
            while True:
                result = self.ssh_run(target, command, timeout=30)
                if getattr(result, "returncode", 1) == 0:
                    ssh_failures = 0
                    status = parse_status(str(getattr(result, "stdout", "")))
                    phase = self._advance(dep, phase, status)
                    if status.exit_code is not None:
                        raise self._engine_died(status, phase)
                    log_seen = log_seen or status.log_exists or bool(status.log.strip())
                    if not log_seen and self.clock() - started > self.t.engine_start_s:
                        raise DeployError(
                            "The engine never started on the instance",
                            hint="The onstart script did not run. Check `summon logs`.",
                            phase=phase,
                            host_problem=True,
                        )
                    if status.downloaded is not None:
                        download.add(self.clock(), status.downloaded)
                    if phase is Phase.DOWNLOADING and download.best > 0:
                        self.progress(phase, download.describe())
                        warned_slow = warned_slow or self._warn_if_slow(dep, download)
                    else:
                        self.progress(phase, status.last_line[:160])
                    if phase is Phase.DOWNLOADING:
                        # also with nothing downloaded yet: a host that cannot fetch at all
                        self._check_download(phase, status, download)
                else:
                    ssh_failures += 1
                    self._check_instance_alive(dep, phase, ssh_failures)

                tunnel = self._ensure_tunnel(tunnel, target)
                if tunnel is not None and health.is_ready(
                    self.http,
                    tunnel.base_url,
                    health_path=self.engine.health_path,
                    api_key=spec.api_key,
                    served_name=spec.served_name,
                ):
                    db.update(
                        dep,
                        status=Phase.READY.value,
                        ready_at=db.now(),
                        local_port=tunnel.local_port,
                        last_activity_at=db.now(),
                    )
                    self.progress(Phase.READY, tunnel.base_url)
                    return tunnel

                if self.clock() - max(started, download.last_growth or started) > self.t.engine_s:
                    raise DeployError(
                        f"The model was not ready after {int(self.t.engine_s // 60)} minutes",
                        hint="Slow download or a stuck engine. See the log below.",
                        phase=phase,
                        log_tail=status.log,
                    )
                self.sleep(self.t.poll_s)
        except BaseException:
            if tunnel is not None:
                tunnel.close()
            raise

    def run(self, dep: db.Deployment, spec: DeploySpec, offer: Offer, disk_gib: float) -> Running:
        """All steps. The caller owns cleanup (destroy) when this raises."""
        self.create(dep, spec, offer, disk_gib)
        inst = self.wait_instance(dep)
        target = self.connect(dep, inst)
        tunnel = self.wait_engine(dep, target, spec)
        return Running(dep, target, tunnel)

    def resume(self, dep: db.Deployment, spec: DeploySpec) -> Running:
        """Keep waiting on the same instance after a :attr:`DeployError.resumable` error."""
        if self.target is None:
            raise SummonError("Nothing to resume: the instance was never reached")
        tunnel = self.wait_engine(dep, self.target, spec)
        return Running(dep, self.target, tunnel)

    # ----------------------------------------------------------------------- helpers

    def _check_download(
        self, phase: Phase, status: EngineStatus, download: DownloadTracker
    ) -> None:
        if not download.stalled(self.clock()):
            return
        minutes = round(self.t.download_stall_s / 60)
        raise DeployError(
            f"The weight download stalled: no progress for {minutes} min ({download.describe()})",
            hint="The host's network is slow or stuck; another machine usually fixes it.",
            phase=phase,
            log_tail=status.log,
            host_problem=True,
            resumable=True,
        )

    def _warn_if_slow(self, dep: db.Deployment, download: DownloadTracker) -> bool:
        """Warn once the time left exceeds ``slow_download_s``; True when warned."""
        eta = download.eta_s
        if eta is None or download.measured_s < 60 or eta <= self.t.slow_download_s:
            return False
        cost = f", about ${dep.dph * eta / 3600:.2f} more" if dep.dph else ""
        self.warn(
            f"Slow download: {download.describe()}{cost} before the model even loads. "
            "Ctrl+C stops it; a quantized version (AWQ/GPTQ/GGUF) downloads much faster."
        )
        return True

    def _phase(self, dep: db.Deployment, phase: Phase, detail: str = "") -> None:
        if dep.status != phase.value:
            db.update(dep, status=phase.value)
        self.progress(phase, detail)

    def _advance(self, dep: db.Deployment, phase: Phase, status: EngineStatus) -> Phase:
        """Move forward (never back) to the furthest phase the log shows."""
        best = phase
        for line in status.log.splitlines():
            seen = self.engine.phase_from_log(line)
            if seen is not None and PHASES.index(seen) > PHASES.index(best):
                best = seen
        if best != phase:
            self._phase(dep, best, status.last_line[:160])
        return best

    def _engine_died(self, status: EngineStatus, phase: Phase) -> DeployError:
        failure = self.engine.failure_from_log(status.log)
        if failure is not None:
            return DeployError(
                failure.message,
                failure.hint,
                phase=phase,
                log_tail=status.log,
                host_problem=failure.host_problem,
            )
        return DeployError(
            f"The engine exited (code {status.exit_code})",
            hint="See the log below.",
            phase=phase,
            log_tail=status.log,
        )

    def _check_instance_alive(self, dep: db.Deployment, phase: Phase, ssh_failures: int) -> None:
        if ssh_failures < 3:
            return  # brief SSH hiccups are normal
        assert dep.instance_id is not None
        inst = self.client.get_instance(dep.instance_id)
        if inst is None or not inst.is_running:
            state = "is gone" if inst is None else f"is {inst.status}"
            hint = (inst.failure if inst else None) or "The host may have failed."
            if dep.interruptible and inst is not None:
                hint = "Interruptible instances stop when someone outbids them."
            raise DeployError(
                f"The instance {state}",
                hint=hint,
                phase=phase,
                host_problem=True,
            )

    def _ensure_tunnel(self, tunnel: Tunnel | None, target: SshTarget) -> Tunnel | None:
        try:
            if tunnel is None:
                return self.tunnel_factory(target, self.engine.port).open()
            return tunnel.ensure()
        except SummonError:
            return None  # retried on the next poll
