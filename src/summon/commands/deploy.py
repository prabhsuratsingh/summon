"""``summon deploy | ls | destroy | tunnel | logs``: deployments by name."""

from typing import Annotated

import httpx
import typer

from summon.core import config, db, secrets
from summon.core.errors import SummonError
from summon.deploy import health, remote
from summon.deploy.remote import SshTarget, Tunnel
from summon.engines import registry
from summon.engines.base import HEARTBEAT_COMMAND, LOG_FILE
from summon.providers.vast.client import LABEL_PREFIX, VastClient
from summon.providers.vast.models import Instance
from summon.providers.vast.session import client_from_secrets
from summon.ui import deploy_wizard, tables
from summon.ui.cli_support import console, friendly_errors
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
        yes=yes,
        keep=keep,
    )
    with client_from_secrets() as client:
        deploy_wizard.run_deploy(console, QuestionaryPrompter(), client, opts)


# --------------------------------------------------------------------------- ls


def reconcile(
    client: VastClient,
) -> tuple[list[tuple[db.Deployment, Instance | None]], list[Instance]]:
    """Sync local records with Vast: mark vanished instances destroyed, find unknown ones.

    Returns ``(deployments with their instance, summon-labelled instances not in the DB)``.
    """
    live = {i.id: i for i in client.list_instances(LABEL_PREFIX)}
    rows: list[tuple[db.Deployment, Instance | None]] = []
    known: set[int] = set()
    for dep in db.list_all():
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


def list_deployments(
    all_: Annotated[bool, typer.Option("--all", help="Include destroyed and failed.")] = False,
) -> None:
    """List deployments with status and cost."""
    with client_from_secrets() as client, console.status("Checking Vast.ai..."):
        rows, orphans = reconcile(client)
    shown = rows if all_ else [(d, i) for d, i in rows if d.is_active]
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


def _resolve(ref: str) -> db.Deployment:
    dep = db.get(ref)
    if dep is None:
        raise SummonError(f"No deployment named '{ref}'", hint="See `summon ls --all`.")
    return dep


def destroy(
    name: Annotated[str, typer.Argument(help="Deployment name (or instance id).")],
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
    name: Annotated[str, typer.Argument(help="Deployment name (or instance id).")],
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
    name: Annotated[str, typer.Argument(help="Deployment name (or instance id).")],
    tail: Annotated[int, typer.Option("--tail", "-n", min=1, max=5000)] = 100,
) -> None:
    """Show the engine log of a deployment."""
    dep = _resolve(name)
    with client_from_secrets() as client, console.status("Fetching the engine log..."):
        _, target = reach(client, dep)
        result = remote.run(target, f"tail -n {tail} {LOG_FILE} 2>&1", timeout=30)
    if result.returncode != 0:
        raise SummonError("Could not read the engine log", hint=result.stderr.strip() or None)
    text = "\n".join(line.rsplit("\r", 1)[-1] for line in result.stdout.splitlines())
    console.print(text.rstrip() or "(empty)", markup=False, highlight=False)


def register(app: typer.Typer) -> None:
    app.command()(friendly_errors(deploy))
    app.command("ls")(friendly_errors(list_deployments))
    app.command()(friendly_errors(destroy))
    app.command()(friendly_errors(tunnel))
    app.command()(friendly_errors(logs))
