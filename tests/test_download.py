"""Weight download progress, stall detection, resume, and stale-record cleanup (Phase 8)."""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, ClassVar

import pytest
from conftest import ScriptedPrompter
from deploy_fakes import FakeSsh, FakeTunnel, FakeVast, details, new_deployment, offer, status
from test_deploy_wizard import console
from test_orchestrator import SPEC, make

from summon.commands.deploy import reconcile
from summon.core import config, db
from summon.core.errors import SummonError
from summon.deploy.download import GB, DownloadTracker
from summon.deploy.orchestrator import (
    DeployError,
    Running,
    Timeouts,
    parse_status,
    status_command,
)
from summon.deploy.remote import SshTarget
from summon.engines import registry
from summon.engines.base import DeploySpec, Phase
from summon.engines.vllm import VllmEngine
from summon.ui import deploy_wizard
from summon.ui.deploy_wizard import DeployOptions

BIG = DeploySpec(**{**SPEC.__dict__, "download_bytes": 10 * GB})


def downloading(nbytes: int | None, log: str = "Downloading model.safetensors") -> str:
    """Status output while the engine downloads, with the bytes marker."""
    mark = "" if nbytes is None else str(nbytes)
    return status(log) + f"__SUMMON_BYTES__={mark}\n"


# --------------------------------------------------------------------------- tracker


def test_tracker_describes_progress_speed_and_time_left() -> None:
    t = DownloadTracker(expected=65 * GB, stall_s=600)
    t.add(0, 30 * GB)
    assert t.describe() == "30.0 / 65.0 GB"  # no speed from a single sample
    t.add(10, 30 * GB + 200_000_000)  # 20 MB/s
    assert t.rate == pytest.approx(20_000_000)
    assert t.describe() == "30.2 / 65.0 GB · 20 MB/s · ~29 min left"


def test_tracker_speed_is_a_recent_average() -> None:
    t = DownloadTracker(expected=None, stall_s=600, window_s=60)
    for second in range(0, 300, 5):  # 100 MB/s for 5 minutes...
        t.add(second, second * 100_000_000)
    for second in range(300, 400, 5):  # ...then 10 MB/s
        t.add(second, 300 * 100_000_000 + (second - 300) * 10_000_000)
    assert t.rate == pytest.approx(10_000_000, rel=0.1)
    assert "GB · 10 MB/s" in t.describe() and "left" not in t.describe()  # no total, no ETA


def test_tracker_stall_needs_a_known_unfinished_total() -> None:
    t = DownloadTracker(expected=10 * GB, stall_s=60)
    t.add(0, 1 * GB)
    t.add(59, 1 * GB)
    assert not t.stalled(59)
    assert t.stalled(60)
    t.add(61, 2 * GB)  # progress resets the clock
    assert not t.stalled(100) and t.stalled(121)

    done = DownloadTracker(expected=10 * GB, stall_s=60)
    done.add(0, int(9.9 * GB))  # finished; the engine is busy loading
    assert done.done and not done.stalled(10_000)
    assert done.describe() == "9.9 / 10.0 GB"

    unknown = DownloadTracker(expected=None, stall_s=60)
    unknown.add(0, GB)
    assert not unknown.stalled(10_000)


def test_tiny_growth_is_not_progress() -> None:
    t = DownloadTracker(expected=10 * GB, stall_s=60)
    t.add(0, GB)
    for second in range(5, 70, 5):
        t.add(second, GB + second * 1000)  # a few KB of metadata, not weights
    assert t.stalled(65)


# --------------------------------------------------------------------------- status command


def test_status_command_measures_the_engines_download_folder() -> None:
    for engine in registry.ENGINES.values():
        command = status_command(engine.download_dir)
        assert command.startswith("touch /workspace/summon/heartbeat")
        assert f"du -s -B1 {engine.download_dir}" in command
    assert "__SUMMON_BYTES__" not in status_command(None)
    assert parse_status(downloading(1234)).downloaded == 1234
    assert parse_status(downloading(None)).downloaded is None  # folder not created yet
    assert parse_status(status("x")).downloaded is None


def test_hf_engines_download_where_summon_measures() -> None:
    spec = DeploySpec(**{**SPEC.__dict__})
    for name in ("vllm", "sglang"):
        engine = registry.get(name)
        assert engine.download_dir == "/workspace/huggingface"
        assert "export HF_HOME=/workspace/huggingface" in engine.onstart(spec)


# --------------------------------------------------------------------------- orchestrator


def test_download_progress_replaces_the_log_line() -> None:
    ssh = FakeSsh(
        [downloading(None), downloading(2 * GB), downloading(3 * GB), status("Loading safetensors")]
    )
    orch, seen = make(FakeVast(), ssh, ready_after=4)
    orch.run(new_deployment(), BIG, offer(), disk_gib=40)
    details_shown = [d for p, d in seen if p is Phase.DOWNLOADING]
    assert "2.0 / 10.0 GB" in details_shown
    assert any(d.startswith("3.0 / 10.0 GB · 200 MB/s") for d in details_shown)


def test_stalled_download_is_a_resumable_host_problem() -> None:
    ssh = FakeSsh([downloading(1 * GB), downloading(2 * GB), downloading(2 * GB)])
    orch, _ = make(
        FakeVast(), ssh, ready_after=10_000,
        timeouts=Timeouts(download_stall_s=60, poll_s=5),
    )  # fmt: skip
    dep = new_deployment()
    with pytest.raises(DeployError, match="stalled: no progress for 1 min") as info:
        orch.run(dep, BIG, offer(), disk_gib=40)
    err = info.value
    assert err.host_problem and err.resumable and err.phase is Phase.DOWNLOADING
    assert "2.0 / 10.0 GB" in err.message
    assert FakeTunnel.instances[0].closed

    # Keep waiting: the same instance, the download picks up again, the model loads.
    ssh.logs = [downloading(5 * GB), downloading(10 * GB), status("Loading safetensors")]
    orch.http = make(FakeVast(), ssh, ready_after=2)[0].http
    running = orch.resume(dep, BIG)
    assert running.target == orch.target and db.get(dep.name).status == "ready"  # type: ignore[union-attr]


def test_slow_download_warns_once_with_the_cost() -> None:
    ssh = FakeSsh([downloading(n * 10_000_000) for n in range(1, 40)])  # 2 MB/s
    orch, _ = make(
        FakeVast(), ssh, ready_after=38,
        timeouts=Timeouts(slow_download_s=45 * 60, poll_s=5),
    )  # fmt: skip
    warnings: list[str] = []
    orch.warn = warnings.append
    dep = new_deployment()
    db.update(dep, dph=1.0)
    orch.wait_engine(dep, SshTarget("1.2.3.4", 22, None, Path("kh")), BIG)
    assert len(warnings) == 1
    assert warnings[0].startswith("Slow download: ") and "more before the model" in warnings[0]
    assert "$1.3" in warnings[0]  # ~83 min left at $1/hr


def test_engine_timeout_counts_from_the_last_progress() -> None:
    growing = [downloading(n * 100_000_000) for n in range(1, 31)]  # 150 s of progress
    ssh = FakeSsh([*growing, downloading(30 * 100_000_000)])  # then flat (no total known)
    clock_seen: list[float] = []
    orch, _ = make(FakeVast(), ssh, ready_after=10_000, timeouts=Timeouts(engine_s=60, poll_s=5))
    with pytest.raises(DeployError, match="not ready after"):
        try:
            orch.run(new_deployment(), SPEC, offer(), disk_gib=40)
        finally:
            clock_seen.append(orch.clock())
    assert clock_seen[0] >= 150 + 60  # a plain 60 s budget would have failed at 60 s


def test_timeouts_from_settings() -> None:
    t = Timeouts.from_settings(10, 45)
    assert t.download_stall_s == 600 and t.slow_download_s == 2700
    off = Timeouts.from_settings(0, 0)
    assert off.download_stall_s == float("inf") and off.slow_download_s == float("inf")


# --------------------------------------------------------------------------- wizard


class ResumableOrchestrator:
    """Stalls once, then finishes on resume() - or follows ``outcomes`` per attempt."""

    outcomes: ClassVar[list[BaseException | None]] = []
    calls: ClassVar[list[str]] = []
    kwargs: ClassVar[list[dict[str, Any]]] = []

    def __init__(self, client: FakeVast, engine: Any, **kw: Any) -> None:
        self.client = client
        ResumableOrchestrator.kwargs.append(kw)

    def _next(self, dep: db.Deployment) -> Running:
        outcome = ResumableOrchestrator.outcomes.pop(0)
        if outcome is not None:
            raise outcome
        db.update(dep, status="ready")
        target = SshTarget("1.2.3.4", 22, None, Path("kh"))
        return Running(dep, target, FakeTunnel(target, 8000))  # type: ignore[arg-type]

    def run(
        self, dep: db.Deployment, spec: Any, offer_: Any, disk_gib: float, spares: Any = ()
    ) -> Running:
        ResumableOrchestrator.calls.append(f"run:{offer_.id}")
        instance_id = self.client.create_instance(offer_.id, label=dep.label, image="x")
        db.update(dep, instance_id=instance_id, machine_id=offer_.machine_id, dph=offer_.dph_total)
        return self._next(dep)

    def resume(self, dep: db.Deployment, spec: Any) -> Running:
        ResumableOrchestrator.calls.append("resume")
        return self._next(dep)


def _stall() -> DeployError:
    return DeployError(
        "The weight download stalled", phase=Phase.DOWNLOADING, host_problem=True, resumable=True
    )


def _deploy(vast: FakeVast, answers: list[Any], outcomes: list[BaseException | None]) -> Any:
    ResumableOrchestrator.outcomes = outcomes
    ResumableOrchestrator.calls = []
    ResumableOrchestrator.kwargs = []
    plan = deploy_wizard.make_plan(details("Qwen/Qwen2.5-0.5B-Instruct"), VllmEngine(), 4096, 1)
    return deploy_wizard.deploy(
        console(), ScriptedPrompter(answers), vast,  # type: ignore[arg-type]
        plan, offer(1, 100), DeployOptions(model=plan.details.repo_id), 2.0,
        orchestrator_factory=ResumableOrchestrator,  # type: ignore[arg-type]
    )  # fmt: skip


def test_keep_waiting_after_a_stall_resumes_the_same_instance() -> None:
    config.set_value("deploy.download_stall_minutes", "7")
    vast = FakeVast()
    running = _deploy(vast, ["wait"], [_stall(), None])
    assert ResumableOrchestrator.calls == ["run:1", "resume"]
    assert running is not None and vast.destroyed == []
    assert len(vast.created) == 1
    assert ResumableOrchestrator.kwargs[0]["timeouts"].download_stall_s == 7 * 60
    assert callable(ResumableOrchestrator.kwargs[0]["warn"])


def test_stall_can_move_to_another_machine() -> None:
    vast = FakeVast()
    running = _deploy(vast, ["retry", 0, True], [_stall(), None])
    assert ResumableOrchestrator.calls == ["run:1", "run:2"]
    assert running is not None and vast.destroyed == [vast.created[0]["id"]]


def test_cancel_at_the_retry_prompt_does_not_leave_creating() -> None:
    """The f65c bug: failure -> destroy -> reset to creating -> user quits at the GPU picker."""
    vast = FakeVast()
    host = DeployError("host broke", phase=Phase.PULLING_IMAGE, host_problem=True)
    with pytest.raises(SummonError, match="Cancelled"):
        _deploy(vast, ["retry", -1], [host])  # -1: "Cancel" in the GPU picker
    (dep,) = db.list_all()
    assert dep.status == db.FAILED and dep.instance_id is None and not dep.is_active


def _record(name: str, age: timedelta, instance_id: int | None = None) -> db.Deployment:
    created = (datetime.now(tz=UTC) - age).isoformat(timespec="seconds")
    return db.insert(
        db.Deployment(
            name=name, model_id="m", engine="vllm", served_name="m", context=4096,
            remote_port=8000, status="creating", created_at=created, instance_id=instance_id,
        )
    )  # fmt: skip


def test_reconcile_retires_old_records_without_an_instance() -> None:
    vast = FakeVast()
    old = _record("old-0001", timedelta(hours=2))
    fresh = _record("fresh-0001", timedelta(minutes=2))  # maybe still choosing a GPU
    reconcile(vast)  # type: ignore[arg-type]
    assert db.get(old.name).status == db.FAILED  # type: ignore[union-attr]
    assert db.get(fresh.name).status == "creating"  # type: ignore[union-attr]


def test_reconcile_adopts_an_unrecorded_instance_by_label() -> None:
    vast = FakeVast()
    dep = _record("lost-0001", timedelta(hours=2))
    instance_id = vast.create_instance(1, label=dep.label)
    _, orphans = reconcile(vast)  # type: ignore[arg-type]
    stored = db.get(dep.name)
    assert stored is not None and stored.instance_id == instance_id and stored.is_active
    assert orphans == []


def test_a_brief_double_count_does_not_end_or_freeze_the_download() -> None:
    """Live: 0.5 -> 1.1 -> 4.3 -> 3.1 GB on disk for a 3.1 GB model (a finished file held
    twice for a moment). With several files, the dip must not look like a stall."""
    t = DownloadTracker(expected=10 * GB, stall_s=60)
    t.add(0, 2 * GB)
    t.add(10, 7 * GB)  # 5 GB downloaded, and that finished file briefly on disk twice
    t.add(20, 7 * GB)
    t.add(30, 5 * GB)  # the partial copy deleted: 5 GB really downloaded
    assert not t.done and t.describe().startswith("5.0 / 10.0 GB")
    for second in range(40, 100, 10):  # file 2 downloads, still below the old 7 GB peak
        t.add(second, 5 * GB + (second - 30) * 10_000_000)
    assert not t.stalled(100)
    assert t.best == 7 * GB and t.current < t.best


HF_UNREACHABLE = """\
  File "/usr/local/lib/python3.12/dist-packages/transformers/utils/hub.py", line 620
    raise OSError(
OSError: We couldn't connect to 'https://huggingface.co' to load the files, and couldn't find \
them in the cached files.
Check your internet connection or see how to run the library in offline mode at \
'https://huggingface.co/docs/transformers/installation#offline-mode'.
"""


def test_unreachable_hugging_face_is_a_host_problem() -> None:
    """Live (RTX 5090 host, Nemotron NVFP4): reported as just "exited (code 1)" before."""
    for name in ("vllm", "sglang", "llamacpp", "ollama"):
        failure = registry.get(name).failure_from_log(HF_UNREACHABLE)
        assert failure is not None and failure.host_problem, name
        assert "could not reach Hugging Face" in failure.message
    ollama_log = (
        'Error: pull model manifest: Get "https://huggingface.co/v2/...": dial tcp '
        "1.2.3.4:443: i/o timeout"
    )
    assert registry.get("ollama").failure_from_log(ollama_log) is not None


def test_engine_exit_after_hf_retries_offers_another_machine() -> None:
    ssh = FakeSsh(
        [
            downloading(0, "Retrying in 8s [Retry 5/5]."),
            status(HF_UNREACHABLE, exit_code=1) + "__SUMMON_BYTES__=0\n",
        ]
    )
    orch, _ = make(FakeVast(), ssh, ready_after=10_000)
    with pytest.raises(DeployError, match="could not reach Hugging Face") as info:
        orch.run(new_deployment(), BIG, offer(), disk_gib=40)
    assert info.value.host_problem


def test_nothing_downloaded_at_all_also_stalls() -> None:
    ssh = FakeSsh([downloading(0, "Retrying in 8s [Retry 1/5].")])
    orch, _ = make(
        FakeVast(), ssh, ready_after=10_000, timeouts=Timeouts(download_stall_s=60, poll_s=5)
    )
    with pytest.raises(DeployError, match="stalled") as info:
        orch.run(new_deployment(), BIG, offer(), disk_gib=40)
    assert info.value.host_problem and "0.0 / 10.0 GB" in info.value.message


def test_hf_engines_download_in_high_performance_mode() -> None:
    spec = DeploySpec(**{**SPEC.__dict__})
    for name in ("vllm", "sglang"):
        assert "export HF_XET_HIGH_PERFORMANCE=1" in registry.get(name).onstart(spec)


def test_no_slow_warning_before_the_download_really_starts() -> None:
    from summon.deploy.download import DownloadTracker

    t = DownloadTracker(expected=2_100_000_000, stall_s=600)
    t.add(0, 1_000_000)
    t.add(70, 3_000_000)  # small files first: ~30 KB/s, "~17 h left"
    assert t.eta_s is not None and t.eta_s > 3600 and not t.settled
    t.add(80, 120_000_000)
    assert t.settled  # 5% of 2.1 GB
    assert DownloadTracker(expected=None, stall_s=600).settled is False
