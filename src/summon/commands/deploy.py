"""``summon deploy | ls | destroy | tunnel | logs``: deployments by name."""

import dataclasses
import subprocess
from datetime import UTC, datetime
from typing import Annotated

import httpx
import typer
from rich.panel import Panel
from rich.text import Text

from summon.core import config, db, secrets
from summon.core.errors import SummonError
from summon.deploy import health, remote
from summon.deploy.download import GB
from summon.deploy.orchestrator import parse_status, status_command
from summon.deploy.remote import SshTarget, Tunnel
from summon.engines import registry
from summon.engines.base import HEARTBEAT_COMMAND, LOG_FILE
from summon.providers.vast.client import LABEL_PREFIX, VastClient
from summon.providers.vast.models import Instance
from summon.providers.vast.session import client_from_secrets
from summon.ui import deploy_wizard, tables
from summon.ui import pause as pause_ui
from summon.ui.cli_support import JSON_HELP, console, emit_json, friendly_errors
from summon.ui.prompts import QuestionaryPrompter


def deploy(
    model: Annotated[
        str | None, typer.Option("--model", "-m", help="HF repo id; skips the search.")
    ] = None,
    engine: Annotated[
        str | None, typer.Option("--engine", "-e", help="vllm | sglang | llamacpp | ollama")
    ] = None,
    variant: Annotated[
        str | None, typer.Option("--variant", help="GGUF quantization, e.g. Q4_K_M.")
    ] = None,
    context: Annotated[
        int | None, typer.Option("--context", help="Max tokens per conversation.")
    ] = None,
    num_gpus: Annotated[int, typer.Option("--gpus", min=1, max=8, help="GPUs (TP).")] = 1,
    gpu: Annotated[
        list[str] | None, typer.Option("--gpu", help="Only this GPU model, repeatable.")
    ] = None,
    country: Annotated[list[str] | None, typer.Option("--country", help="2-letter code.")] = None,
    max_price: Annotated[
        float | None, typer.Option("--max-price", help="Max $/hr (default: budget.max_dph).")
    ] = None,
    offer: Annotated[
        int | None, typer.Option("--offer", help="Rent this offer id from `summon gpus search`.")
    ] = None,
    interruptible: Annotated[
        bool,
        typer.Option(
            "--interruptible", help="Bid for a cheaper GPU that stops if someone outbids you."
        ),
    ] = False,
    race: Annotated[
        int | None,
        typer.Option(
            "--race",
            min=1,
            max=3,
            help="Rent N hosts, keep the first that starts, destroy the rest (costs a few "
            "cents per extra host).",
        ),
    ] = None,
    yes: Annotated[
        bool, typer.Option("--yes", "-y", help="No prompts: cheapest GPU, defaults, auto-retry.")
    ] = False,
    keep: Annotated[
        bool, typer.Option("--keep", help="Leave the instance running at the end.")
    ] = False,
) -> None:
    """Search a model, pick an engine and a GPU, and deploy it."""
    if yes and not model:
        raise SummonError(
            "--yes needs --model", hint="e.g. summon deploy -m Qwen/Qwen2.5-0.5B-Instruct -y"
        )
    opts = deploy_wizard.DeployOptions(
        model=model,
        engine=engine,
        context=context,
        num_gpus=num_gpus,
        gpu_names=gpu or [],
        countries=country or [],
        max_price=max_price,
        offer_id=offer,
        variant=variant,
        interruptible=interruptible,
        race=race,
        yes=yes,
        keep=keep,
    )
    with client_from_secrets() as client:
        deploy_wizard.run_deploy(console, QuestionaryPrompter(), client, opts)


# --------------------------------------------------------------------------- ls


ABANDONED_AFTER_S = 3600  # a deploy with no instance this old is not still choosing a GPU


def _age_s(dep: db.Deployment) -> float:
    return (datetime.now(tz=UTC) - datetime.fromisoformat(dep.created_at)).total_seconds()


def reconcile(
    client: VastClient,
) -> tuple[list[tuple[db.Deployment, Instance | None]], list[Instance]]:
    """Sync local records with Vast: mark vanished instances destroyed, find unknown ones.

    Returns ``(deployments with their instance, summon-labelled instances not in the DB)``.
    """
    live = {i.id: i for i in client.list_instances(LABEL_PREFIX)}
    by_label = {i.label: i for i in live.values() if i.label}
    rows: list[tuple[db.Deployment, Instance | None]] = []
    known: set[int] = set()
    for dep in db.list_all():
        if dep.is_active and dep.instance_id is None:
            if dep.label in by_label:  # created, but the id never got recorded
                db.update(dep, instance_id=by_label[dep.label].id)
            elif _age_s(dep) > ABANDONED_AFTER_S:
                db.update(
                    dep, status=db.FAILED, error=dep.error or "ended with no instance running"
                )
        inst = live.get(dep.instance_id) if dep.instance_id is not None else None
        if dep.instance_id is not None:
            known.add(dep.instance_id)
        if dep.is_active and inst is None and dep.instance_id is not None:
            db.update(
                dep,
                status=db.DESTROYED,
                destroyed_at=db.now(),
                error="gone from Vast.ai",
                cost_usd=(dep.cost_usd or 0.0) + deploy_wizard.vanished_cost(dep),
            )
            secrets.delete_deployment_key(dep.name)
        rows.append((dep, inst))
    orphans = [i for i in live.values() if i.id not in known]
    return rows, orphans


def instance_json(inst: Instance) -> dict[str, object]:
    return {
        "id": inst.id,
        "label": inst.label,
        "status": inst.status,
        "dph_total": inst.dph_total,
        "uptime_hours": round(inst.uptime_hours, 4),
        "cost_so_far": round(inst.cost_so_far, 4),
    }


def deployment_json(dep: db.Deployment, inst: Instance | None) -> dict[str, object]:
    """A deployment for ``--json``: the local record plus what Vast says now."""
    data: dict[str, object] = dict(dataclasses.asdict(dep))
    data.pop("id", None)
    data["active"] = dep.is_active
    data["instance"] = instance_json(inst) if inst is not None and dep.is_active else None
    return data


def list_deployments(
    all_: Annotated[bool, typer.Option("--all", help="Include destroyed and failed.")] = False,
    json_: Annotated[bool, typer.Option("--json", help=JSON_HELP)] = False,
) -> None:
    """List deployments with status and cost."""
    with client_from_secrets() as client, console.status("Checking Vast.ai..."):
        rows, orphans = reconcile(client)
    shown = rows if all_ else [(d, i) for d, i in rows if d.is_active]
    if json_:
        emit_json(
            {
                "deployments": [deployment_json(d, i) for d, i in shown],
                "unknown_summon_instances": [instance_json(i) for i in orphans],
            }
        )
        return
    if shown:
        console.print(tables.deployments_table(shown))
        burn = sum(d.dph or 0 for d, i in shown if d.is_active and i is not None and i.is_running)
        if burn:
            console.print(f"Running cost: [bold]${burn:.3f}/hr[/]")
    else:
        console.print("No running deployments." + ("" if all_ else " (--all shows past ones.)"))
    if orphans:
        console.print(
            "[yellow]Instances labelled summon: that this computer has no record of:[/] "
            + ", ".join(f"{i.id} ({i.label}, {i.status})" for i in orphans)
        )
        console.print("[dim]Inspect: summon vast instances   Destroy: summon vast destroy <id>[/]")


# --------------------------------------------------------------------------- destroy


def _resolve(ref: str | None, status: str | None = None) -> db.Deployment:
    """By name or instance id; without one, the only active deployment (with ``status``)."""
    if ref is None:
        active = [d for d in db.list_all(active_only=True) if status is None or d.status == status]
        if len(active) == 1:
            return active[0]
        kind = f"{status} deployment" if status else "active deployment"
        if not active:
            raise SummonError(f"No {kind}", hint="See `summon ls --all`.")
        raise SummonError(
            f"{len(active)} {kind}s: say which one",
            hint="Names: " + ", ".join(d.name for d in active),
        )
    dep = db.get(ref)
    if dep is None:
        raise SummonError(f"No deployment named '{ref}'", hint="See `summon ls --all`.")
    return dep


def destroy(
    name: Annotated[
        str | None, typer.Argument(help="Deployment name (default: the only active one).")
    ] = None,
    yes: Annotated[bool, typer.Option("--yes", "-y")] = False,
) -> None:
    """Destroy a deployment's instance and stop billing."""
    dep = _resolve(name)
    if not dep.is_active and dep.status != db.FAILED:
        console.print(f"{dep.name} is already {dep.status}.")
        return
    with client_from_secrets() as client:
        inst = client.get_instance(dep.instance_id) if dep.instance_id is not None else None
        if inst is not None and not (inst.label or "").startswith(LABEL_PREFIX):
            raise SummonError(
                f"Instance {inst.id} is not labelled summon: - refusing to destroy it",
                hint="Use `summon vast destroy` if you really mean it.",
            )
        cost = f", ~${inst.cost_so_far:.2f} so far" if inst else ""
        console.print(f"{dep.name}: {dep.model_id} on {dep.gpu_name or '?'}{cost}.")
        if not yes and not QuestionaryPrompter().confirm("Destroy it?", default=True):
            raise typer.Exit(code=1)
        if inst is None:
            dep.instance_id = None  # nothing left on Vast; just record it
        deploy_wizard.destroy_deployment(client, dep)
    console.print(f"[green]Destroyed {dep.name}.[/] Billing stopped.")


# --------------------------------------------------------------------------- tunnel, logs


def reach(client: VastClient, dep: db.Deployment) -> tuple[Instance, SshTarget]:
    if dep.status == db.PAUSED:
        raise SummonError(f"{dep.name} is paused", hint=f"Resume it: summon resume {dep.name}")
    if not dep.is_active or dep.instance_id is None:
        raise SummonError(f"{dep.name} is {dep.status}", hint="Deploy again with `summon deploy`.")
    inst = client.get_instance(dep.instance_id)
    if inst is None:
        db.update(dep, status=db.DESTROYED, destroyed_at=db.now(), error="gone from Vast.ai")
        raise SummonError(f"Instance {dep.instance_id} no longer exists on Vast.ai")
    if not inst.is_running:
        raise SummonError(f"Instance {inst.id} is {inst.status}", hint=inst.failure)
    targets = remote.targets_for(inst.ssh_endpoints, inst.id, config.load().ssh.key_path)
    target, error = remote.first_reachable(targets)
    if target is None:
        raise SummonError(f"Could not SSH into instance {inst.id}", hint=error or None)
    return inst, target


def tunnel(
    name: Annotated[
        str | None, typer.Argument(help="Deployment name (default: the only active one).")
    ] = None,
    port: Annotated[int | None, typer.Option("--port", help="Local port.")] = None,
) -> None:
    """Reopen the SSH tunnel to a deployment and print its endpoint."""
    dep = _resolve(name)
    api_key = secrets.get_deployment_key(dep.name)
    if not api_key:
        raise SummonError(f"No API key stored for {dep.name}")
    engine = registry.get(dep.engine)
    with client_from_secrets() as client, console.status(f"Connecting to {dep.name}..."):
        _, target = reach(client, dep)
    with (
        Tunnel(target, dep.remote_port, port or dep.local_port) as tun,
        httpx.Client(timeout=10.0) as http,
    ):
        ready = health.is_ready(
            http, tun.base_url, health_path=engine.health_path, api_key=api_key,
            served_name=dep.served_name,
        )  # fmt: skip
        db.update(dep, local_port=tun.local_port, last_activity_at=db.now())
        console.print(deploy_wizard.endpoint_panel(tun.base_url, api_key, dep.served_name))
        if not ready:
            console.print(
                f"[yellow]The engine is not answering yet.[/] Check: summon logs {dep.name}"
            )
        try:
            with remote.Heartbeat(target, HEARTBEAT_COMMAND):
                console.input("Tunnel open. Press [bold]Enter[/] to close it... ")
        except (KeyboardInterrupt, EOFError):
            console.print()
    console.print(f"[dim]Tunnel closed. {dep.name} is still running: summon destroy {dep.name}[/]")


def logs(
    name: Annotated[
        str | None, typer.Argument(help="Deployment name (default: the only active one).")
    ] = None,
    tail: Annotated[int, typer.Option("--tail", "-n", min=1, max=5000)] = 100,
    follow: Annotated[
        bool, typer.Option("--follow", "-f", help="Keep printing new lines until Ctrl+C.")
    ] = False,
) -> None:
    """Show the engine log of a deployment."""
    dep = _resolve(name)
    with client_from_secrets() as client, console.status("Connecting..."):
        _, target = reach(client, dep)
    if follow:
        console.print(f"[dim]Following the engine log of {dep.name}. Ctrl+C stops.[/]")
        try:
            with remote.Heartbeat(target, HEARTBEAT_COMMAND):
                subprocess.run(
                    target.command(f"tail -n {tail} -F {LOG_FILE}"),
                    stdin=subprocess.DEVNULL,
                    check=False,
                )
        except KeyboardInterrupt:
            console.print()
        return
    with console.status("Fetching the engine log..."):
        result = remote.run(target, f"tail -n {tail} {LOG_FILE} 2>&1", timeout=30)
    if result.returncode != 0:
        raise SummonError("Could not read the engine log", hint=result.stderr.strip() or None)
    text = "\n".join(line.rsplit("\r", 1)[-1] for line in result.stdout.splitlines())
    console.print(text.rstrip() or "(empty)", markup=False, highlight=False)


def status(
    name: Annotated[
        str | None, typer.Argument(help="Deployment name (default: the only active one).")
    ] = None,
    lines: Annotated[int, typer.Option("--lines", "-n", min=0, max=500)] = 15,
    json_: Annotated[bool, typer.Option("--json", help=JSON_HELP)] = False,
) -> None:
    """Detailed status of one deployment, with download progress and the last log lines."""
    dep = _resolve(name)
    engine = registry.get(dep.engine)
    with client_from_secrets() as client, console.status("Checking Vast.ai..."):
        inst = client.get_instance(dep.instance_id) if dep.instance_id is not None else None
        if dep.is_active and dep.instance_id is not None and inst is None:
            reconcile(client)  # gone from Vast: record it (with its cost) before showing it
            dep = _resolve(dep.name)
        engine_status = None
        if dep.is_active and inst is not None and inst.is_running and inst.ssh_endpoints:
            targets = remote.targets_for(inst.ssh_endpoints, inst.id, config.load().ssh.key_path)
            target, _ = remote.first_reachable(targets)
            if target is not None:
                result = remote.run(target, status_command(engine.download_dir), timeout=30)
                if result.returncode == 0:
                    engine_status = parse_status(result.stdout)
    if json_:
        engine_json = None
        if engine_status is not None:
            engine_json = {
                "downloaded_bytes": engine_status.downloaded,
                "exit_code": engine_status.exit_code,
                "log_tail": engine_status.log.splitlines()[-lines:] if lines else [],
            }
        emit_json({**deployment_json(dep, inst), "engine_status": engine_json})
        return
    console.print(tables.deployment_view(dep, inst))
    if engine_status is None:
        if dep.is_active and inst is not None and not inst.is_running:
            console.print(f"[yellow]Instance is {inst.status}.[/] {inst.failure or ''}")
        return
    if engine_status.downloaded:
        console.print(f"Downloaded   : {engine_status.downloaded / GB:.1f} GB of weights")
    if engine_status.exit_code is not None:
        console.print(f"[red]The engine exited (code {engine_status.exit_code}).[/]")
    if lines and engine_status.log.strip():
        tail = "\n".join(engine_status.log.splitlines()[-lines:])
        console.print(Panel(Text(tail), title="Engine log (last lines)", border_style="dim"))


def _check_label(client: VastClient, dep: db.Deployment) -> None:
    inst = client.get_instance(dep.instance_id) if dep.instance_id is not None else None
    if inst is not None and not (inst.label or "").startswith(LABEL_PREFIX):
        raise SummonError(f"Instance {inst.id} is not labelled summon: - refusing to touch it")


def pause(
    name: Annotated[
        str | None, typer.Argument(help="Deployment name (default: the only active one).")
    ] = None,
) -> None:
    """Stop a deployment but keep its disk: only storage bills, and a resume takes ~1 min."""
    dep = _resolve(name)
    with client_from_secrets() as client:
        _check_label(client, dep)
        pause_ui.pause_deployment(console, client, dep)


def resume(
    name: Annotated[
        str | None, typer.Argument(help="Deployment name (default: the only active one).")
    ] = None,
    keep: Annotated[bool, typer.Option("--keep", help="Don't ask about it after chat.")] = False,
) -> None:
    """Start a paused deployment again (skips the image and weight downloads), then chat."""
    dep = _resolve(name, status=db.PAUSED)
    prompter = QuestionaryPrompter()
    with client_from_secrets() as client:
        _check_label(client, dep)
        running = pause_ui.resume_deployment(console, prompter, client, dep)
        if running is not None:
            deploy_wizard.finish(
                console, prompter, client, running, deploy_wizard.DeployOptions(keep=keep)
            )


def register(app: typer.Typer) -> None:
    app.command()(friendly_errors(deploy))
    app.command()(friendly_errors(pause))
    app.command()(friendly_errors(resume))
    app.command("ls")(friendly_errors(list_deployments))
    app.command()(friendly_errors(status))
    app.command()(friendly_errors(destroy))
    app.command()(friendly_errors(tunnel))
    app.command()(friendly_errors(logs))
