"""Pause and resume: stop an instance with its disk kept, start it again later.

A paused instance keeps the engine image and the downloaded weights, so a resume skips
the two slow steps of a deploy (minutes to tens of minutes) and is ready in about a
minute. While paused only the disk bills. The catch: while paused, the GPU is free for
someone else to rent; if it is taken, the resume cannot start and summon offers a fresh
deploy of the same model instead.
"""

import contextlib
import time
from collections.abc import Callable
from datetime import UTC, datetime

from rich.console import Console
from rich.live import Live

from summon import billing
from summon.core import config, db, secrets
from summon.core.errors import SummonError
from summon.deploy import remote
from summon.deploy.orchestrator import DeployError, Orchestrator, Running, Timeouts
from summon.engines import registry
from summon.engines.base import ENGINE_RESTART_COMMAND, DeploySpec, Phase
from summon.providers.vast.client import VastClient
from summon.ui.progress import ProgressView
from summon.ui.prompts import Aborted, Prompter

RESUME_WAIT_S = 5 * 60  # a cached image starts in well under a minute; longer = GPU taken
STOP_WAIT_S = 90


def pausable(dep: db.Deployment) -> str | None:
    """Why ``dep`` cannot be paused, or None."""
    if dep.interruptible:
        return "interruptible instances give up their bid when stopped and may never restart"
    if dep.status != "ready":
        return f"it is {dep.status.replace('_', ' ')}; only a ready deployment can be paused"
    if dep.instance_id is None:
        return "it has no instance"
    return None


def disk_note(dep: db.Deployment) -> str:
    if dep.storage_dph is None:
        return "only the disk bills"
    return f"disk only, ~${dep.storage_dph:.3f}/hr (${dep.storage_dph * 24:.2f}/day)"


def _now() -> str:
    return datetime.now(tz=UTC).isoformat(timespec="seconds")


def pause_deployment(
    console: Console,
    client: VastClient,
    dep: db.Deployment,
    *,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Stop the instance, keep its disk, and record the running stretch's cost."""
    problem = pausable(dep)
    if problem:
        raise SummonError(f"Cannot pause {dep.name}: {problem}")
    assert dep.instance_id is not None
    inst = client.get_instance(dep.instance_id)
    if inst is None:
        raise SummonError(f"Instance {dep.instance_id} no longer exists on Vast.ai")
    stretch = billing.current_stretch_cost(dep, inst)
    client.set_state(dep.instance_id, "stopped")
    deadline = time.monotonic() + STOP_WAIT_S
    with console.status(f"Pausing {dep.name}..."):
        while True:
            now_inst = client.get_instance(dep.instance_id)
            if now_inst is None or not now_inst.is_running:
                break
            if time.monotonic() > deadline:
                console.print("[yellow]Vast has not confirmed the stop yet; it usually follows.[/]")
                break
            sleep(3)
    db.update(
        dep,
        status=db.PAUSED,
        paused_at=_now(),
        running_since=None,
        local_port=None,
        cost_usd=(dep.cost_usd or 0.0) + stretch,
    )
    console.print(
        f"[green]Paused {dep.name}.[/] The GPU is released; {disk_note(dep)}.\n"
        f"[dim]Resume (about a minute): summon resume {dep.name}   "
        f"Destroy: summon destroy {dep.name}[/]"
    )


def _back_to_paused(client: VastClient, dep: db.Deployment) -> None:
    """A resume that did not get its GPU: stop again so it cannot start (and bill) later."""
    assert dep.instance_id is not None
    with contextlib.suppress(SummonError):  # `summon ls` shows whatever state it ends in
        client.set_state(dep.instance_id, "stopped")
    db.update(
        dep,
        status=db.PAUSED,
        cost_usd=(dep.cost_usd or 0.0) + billing.current_stretch_cost(dep, None),
        running_since=None,
        paused_at=_now(),
    )


def variant_of(dep: db.Deployment) -> str | None:
    """The GGUF quantization label a deployment was made with (``repo:Q4_K_M``)."""
    if not dep.model_file:
        return None
    return dep.served_name.rsplit(":", 1)[-1] if ":" in dep.served_name else None


def resume_deployment(
    console: Console,
    prompter: Prompter,
    client: VastClient,
    dep: db.Deployment,
    *,
    orchestrator_factory: Callable[..., Orchestrator] = Orchestrator,
    ssh_run: Callable[..., object] = remote.run,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> Running | None:
    """Start a paused deployment again and wait until the model answers.

    Returns None when it could not be resumed (it is then paused again, or replaced).
    """
    if dep.status != db.PAUSED or dep.instance_id is None:
        raise SummonError(f"{dep.name} is {dep.status}, not paused")
    api_key = secrets.get_deployment_key(dep.name)
    if not api_key:
        raise SummonError(f"No API key stored for {dep.name}")
    settings = config.load()
    engine = registry.get(dep.engine)
    spec = DeploySpec(
        repo_id=dep.model_id,
        served_name=dep.served_name,
        context=dep.context,
        num_gpus=dep.num_gpus,
        api_key=api_key,
        model_file=dep.model_file,
    )
    paused_cost = billing.current_stretch_cost(dep, None)
    client.set_state(dep.instance_id, "running")
    db.update(
        dep,
        status=Phase.PULLING_IMAGE.value,
        cost_usd=(dep.cost_usd or 0.0) + paused_cost,
        paused_at=None,
        running_since=_now(),
    )
    view = ProgressView()
    orch = orchestrator_factory(
        client,
        engine,
        key_path=settings.ssh.key_path,
        progress=view.update,
        warn=lambda message: console.print(f"[yellow]{message}[/]"),
        timeouts=Timeouts(image_s=RESUME_WAIT_S),
    )
    console.print(f"\nResuming [bold]{dep.name}[/] on {dep.gpu_name or 'its GPU'}")
    try:
        with Live(view, console=console, refresh_per_second=4, transient=False):
            view.update(Phase.PULLING_IMAGE, "waiting for the GPU")
            _wait_until_starting(client, dep, sleep=sleep, clock=clock)
            inst = orch.wait_instance(dep)
            target = orch.connect(dep, inst)
            ssh_run(target, ENGINE_RESTART_COMMAND, timeout=60)
            tunnel = orch.wait_engine(dep, target, spec)
        return Running(dep, target, tunnel)
    except DeployError as exc:
        if exc.phase is Phase.PULLING_IMAGE:
            _gpu_not_back(console, prompter, client, dep, exc)
            return None
        console.print(f"[red]Resume failed while '{exc.phase.value}':[/] {exc.message}")
        if exc.log_tail:
            console.print("\n".join(exc.log_tail.splitlines()[-20:]), markup=False)
        _ask_destroy_or_keep(console, prompter, client, dep)
        return None
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted.[/]")
        _ask_destroy_or_keep(console, prompter, client, dep)
        return None


def _wait_until_starting(
    client: VastClient,
    dep: db.Deployment,
    *,
    sleep: Callable[[float], None],
    clock: Callable[[], float],
) -> None:
    """Wait for a resumed instance to leave "exited".

    Seen live: right after the start request Vast still reports ``actual_status="exited"``
    (with ``intended_status="running"`` and "success, running ..."), which the normal
    startup check would take for a dead host. A GPU someone else took keeps it there.
    """
    assert dep.instance_id is not None
    deadline = clock() + RESUME_WAIT_S
    while True:
        inst = client.get_instance(dep.instance_id)
        if inst is None:
            raise DeployError("The paused instance is gone", phase=Phase.PULLING_IMAGE)
        if inst.actual_status not in ("exited", "stopped", "offline"):
            return
        if clock() > deadline:
            raise DeployError(
                f"The instance did not start within {RESUME_WAIT_S // 60} minutes",
                phase=Phase.PULLING_IMAGE,
            )
        sleep(5)


def _gpu_not_back(
    console: Console,
    prompter: Prompter,
    client: VastClient,
    dep: db.Deployment,
    exc: DeployError,
) -> None:
    _back_to_paused(client, dep)
    console.print(
        f"[yellow]The GPU did not come back:[/] {exc.message}. "
        "Someone else is probably using it now. It is paused again."
    )
    try:
        fresh = prompter.select(
            "What now?",
            [
                ("Deploy the same model on another GPU (destroys the paused one)", "fresh"),
                ("Keep it paused and try again later", "keep"),
            ],
            default="fresh",
        )
    except (Aborted, KeyboardInterrupt):
        fresh = "keep"
    if fresh == "keep":
        console.print(f"[dim]Try later: summon resume {dep.name}[/]")
        return
    from summon.ui import deploy_wizard  # the wizard imports this module

    deploy_wizard.destroy_deployment(client, dep)
    console.print(f"[green]Destroyed {dep.name}.[/] Deploying the same model again.")
    deploy_wizard.run_deploy(
        console,
        prompter,
        client,
        deploy_wizard.DeployOptions(
            model=dep.model_id,
            engine=dep.engine,
            context=dep.context,
            num_gpus=dep.num_gpus,
            variant=variant_of(dep),
        ),
    )


def _ask_destroy_or_keep(
    console: Console, prompter: Prompter, client: VastClient, dep: db.Deployment
) -> None:
    from summon.ui import deploy_wizard

    try:
        destroy = prompter.confirm(f"Destroy {dep.name} to stop billing?", default=True)
    except (Aborted, KeyboardInterrupt):
        destroy = False
    if destroy:
        deploy_wizard.destroy_deployment(client, dep, failed="resume failed")
        console.print(f"[green]Destroyed {dep.name}.[/]")
    else:
        console.print(
            f"[yellow]{dep.name} is running and billing.[/] Look around: summon logs {dep.name}"
        )
