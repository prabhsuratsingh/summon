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

_EXIT_MARK = "__SUMMON_EXIT__="
_LOG_MARK = "__SUMMON_LOG__"
STATUS_COMMAND = (
    f"{HEARTBEAT_COMMAND} 2>/dev/null; "  # keeps the on-instance watchdog quiet while we wait
    f"tail -n 80 {LOG_FILE} 2>/dev/null; "
    f"[ -f {LOG_FILE} ] && echo {_LOG_MARK}; "
    f'echo "{_EXIT_MARK}$(cat {EXIT_FILE} 2>/dev/null)"'
)


@dataclass(frozen=True)
class Timeouts:
    image_s: float = 25 * 60  # pull + start the engine image (10 GB for vLLM)
    ssh_s: float = 4 * 60  # SSH accepting connections after "running"
    engine_start_s: float = 4 * 60  # engine log appearing after SSH works
    engine_s: float = 45 * 60  # weights download + load
    poll_s: float = 5.0


class DeployError(SummonError):
    def __init__(
        self,
        message: str,
        hint: str | None = None,
        *,
        phase: Phase,
        log_tail: str = "",
        host_problem: bool = False,
    ) -> None:
        super().__init__(message, hint)
        self.phase = phase
        self.log_tail = log_tail
        self.host_problem = host_problem  # retrying on another machine may help


@dataclass
class EngineStatus:
    log: str  # last lines, progress bars collapsed to their latest state
    log_exists: bool
    exit_code: int | None

    @property
    def last_line(self) -> str:
        lines = [ln for ln in self.log.splitlines() if ln.strip()]
        return lines[-1].strip() if lines else ""


def parse_status(stdout: str) -> EngineStatus:
    lines: list[str] = []
    exit_code: int | None = None
    log_exists = False
    for raw in stdout.splitlines():
        if raw.startswith(_EXIT_MARK):
            value = raw[len(_EXIT_MARK) :].strip()
            exit_code = int(value) if value.lstrip("-").isdigit() else None
        elif raw.strip() == _LOG_MARK:
            log_exists = True
        else:
            # tqdm redraws with \r; keep only the latest state of the bar
            lines.append(raw.rsplit("\r", 1)[-1])
    return EngineStatus("\n".join(lines), log_exists, exit_code)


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
        http: httpx.Client | None = None,
        ssh_run: Callable[..., object] = remote.run,
        tunnel_factory: Callable[[SshTarget, int], Tunnel] = Tunnel,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        timeouts: Timeouts | None = None,
    ) -> None:
        self.client = client
        self.engine = engine
        self.key_path = key_path
        self.progress = progress or (lambda phase, detail: None)
        self.http = http or httpx.Client(timeout=10.0)
        self.ssh_run = ssh_run
        self.tunnel_factory = tunnel_factory
        self.sleep = sleep
        self.clock = clock
        self.t = timeouts or Timeouts()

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
        )
        db.update(
            dep,
            instance_id=instance_id,
            offer_id=offer.id,
            machine_id=offer.machine_id,
            gpu_name=offer.gpu_label,
            dph=offer.dph_total,
        )
        return instance_id

    def wait_instance(self, dep: db.Deployment) -> Instance:
        assert dep.instance_id is not None
        self._phase(dep, Phase.PULLING_IMAGE, "waiting for the host")

        def update(inst: Instance) -> None:
            msg = (inst.status_msg or inst.status).strip().splitlines()
            self.progress(Phase.PULLING_IMAGE, msg[-1][:120] if msg else inst.status)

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
        phase = Phase.DOWNLOADING
        self._phase(dep, phase, "starting the engine")
        started = self.clock()
        tunnel: Tunnel | None = None
        status = EngineStatus("", False, None)
        ssh_failures = 0
        try:
            while True:
                result = self.ssh_run(target, STATUS_COMMAND, timeout=30)
                if getattr(result, "returncode", 1) == 0:
                    ssh_failures = 0
                    status = parse_status(str(getattr(result, "stdout", "")))
                    phase = self._advance(dep, phase, status)
                    if status.exit_code is not None:
                        raise self._engine_died(status, phase)
                    if not status.log_exists and self.clock() - started > self.t.engine_start_s:
                        raise DeployError(
                            "The engine never started on the instance",
                            hint="The onstart script did not run. Check `summon logs`.",
                            phase=phase,
                            host_problem=True,
                        )
                    self.progress(phase, status.last_line[:160])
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

                if self.clock() - started > self.t.engine_s:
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

    # ----------------------------------------------------------------------- helpers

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
            raise DeployError(
                f"The instance {state}",
                hint=(inst.failure if inst else None) or "The host may have failed.",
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
