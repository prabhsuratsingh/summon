"""``summon gpus ...`` (find GPUs) and ``summon vast ...`` (low-level instance control).

The ``vast`` group rents and destroys raw instances by hand. The deploy wizard
(Phase 4) uses the same client calls with an engine and model on top.
"""

import shlex
import time
from typing import Annotated

import typer

from summon import sizing
from summon.core import config, ssh
from summon.core.errors import SummonError
from summon.hub.inspect import inspect_model
from summon.providers.vast.client import DEFAULT_IMAGE, LABEL_PREFIX, VastClient
from summon.providers.vast.models import Instance
from summon.providers.vast.query import OfferQuery
from summon.providers.vast.session import client_from_secrets
from summon.ui import tables
from summon.ui.cli_support import JSON_HELP, console, emit_json, friendly_errors
from summon.ui.prompts import QuestionaryPrompter

gpus_app = typer.Typer(help="Find rentable GPUs on Vast.ai.", no_args_is_help=True)
vast_app = typer.Typer(
    help="Low-level Vast.ai instance control (rent, list, destroy, logs).", no_args_is_help=True
)

DEFAULT_IMAGE_GIB = 15.0  # typical engine image size, used when sizing disk for a model


# --------------------------------------------------------------------------- gpus search


@gpus_app.command("search")
@friendly_errors
def gpus_search(
    vram: Annotated[float, typer.Option("--vram", help="Minimum GB of VRAM per GPU.")] = 0.0,
    model: Annotated[
        str | None,
        typer.Option(
            "--model", "-m", help="Size the search for this HF repo (sets --vram/--disk)."
        ),
    ] = None,
    variant: Annotated[
        str | None, typer.Option("--variant", help="GGUF variant for --model.")
    ] = None,
    context: Annotated[
        int | None, typer.Option("--context", help="Context length for --model.")
    ] = None,
    num_gpus: Annotated[int, typer.Option("--gpus", min=1, max=8, help="GPUs per machine.")] = 1,
    disk: Annotated[float | None, typer.Option("--disk", help="Disk GB to allocate.")] = None,
    max_price: Annotated[float | None, typer.Option("--max-price", help="Max $/hour.")] = None,
    gpu: Annotated[
        list[str] | None, typer.Option("--gpu", help="GPU model, repeatable ('RTX 4090').")
    ] = None,
    country: Annotated[list[str] | None, typer.Option("--country", help="2-letter code.")] = None,
    min_reliability: Annotated[float, typer.Option("--min-reliability")] = 0.98,
    min_down: Annotated[float, typer.Option("--min-down", help="Min download Mbps.")] = 300.0,
    min_cc: Annotated[
        int, typer.Option("--min-cc", help="Min compute capability x100 (750 = Turing).")
    ] = 750,
    interruptible: Annotated[
        bool, typer.Option("--interruptible", help="Cheaper bid instances that can be stopped.")
    ] = False,
    sort: Annotated[
        str, typer.Option("--sort", help="price|reliability|download|dlperf")
    ] = "price",
    limit: Annotated[int, typer.Option("--limit", "-n", min=1, max=100)] = 15,
    json_: Annotated[bool, typer.Option("--json", help=JSON_HELP)] = False,
) -> None:
    """Cheapest matching offers. Use --model to size the search automatically."""
    if sort not in ("price", "reliability", "download", "dlperf"):
        raise SummonError(
            f"Unknown sort '{sort}'", hint="Use price, reliability, download or dlperf."
        )
    title = "Vast.ai offers"
    disk_gib = disk if disk is not None else 40.0
    if model:
        with console.status(f"Sizing {model}..."):
            details = inspect_model(model)
        chosen = details.variant(variant) if variant else details.default_variant()
        weights = chosen.size_bytes if chosen else details.weights_bytes
        if not weights:
            raise SummonError(f"Could not determine the weight size of {model}")
        ctx = context or sizing.default_context(details.max_context)
        est = sizing.estimate(weights, context=ctx, arch=details.arch, params=details.params)
        vram = max(vram, sizing.per_gpu_vram_gib(est, num_gpus))
        if disk is None:
            disk_gib = sizing.disk_gib(weights, image_gib=DEFAULT_IMAGE_GIB)
        label = f"{model}{f' {chosen.label}' if chosen and details.fmt == 'gguf' else ''}"
        title = (
            f"Offers for {label} at {ctx // 1024}k context: "
            f">= {vram:.1f} GB/GPU, {disk_gib:.0f} GB disk"
        )

    query = OfferQuery(
        min_vram_gib=vram,
        num_gpus=num_gpus,
        disk_gib=disk_gib,
        max_dph=max_price,
        min_reliability=min_reliability,
        min_inet_down_mbps=min_down,
        min_compute_cap=min_cc or None,
        gpu_names=gpu or [],
        countries=country or [],
        exclude_countries=config.load().deploy.exclude_countries,
        interruptible=interruptible,
        sort=sort,  # type: ignore[arg-type]
        limit=limit,
    )
    with client_from_secrets() as client, console.status("Searching Vast.ai..."):
        offers = client.search_offers(query)
    if json_:
        emit_json(
            [
                {
                    **o.model_dump(mode="json"),
                    "gpu_label": o.gpu_label,
                    "price_per_hour": o.bid_dph_total() if interruptible else o.dph_total,
                    "bid_price": o.bid_price() if interruptible else None,
                }
                for o in offers
            ]
        )
        if not offers:
            raise typer.Exit(code=1)
        return
    if not offers:
        console.print(
            "[yellow]No offers match.[/] Loosen --max-price, --min-reliability or --min-down."
        )
        raise typer.Exit(code=1)
    console.print(tables.offers_table(offers, interruptible=interruptible, title=title))
    console.print(f"[dim]Rent one by hand: summon vast rent <Offer> --disk {disk_gib:.0f}[/]")


# --------------------------------------------------------------------------- vast instances


@vast_app.command("instances")
@friendly_errors
def vast_instances(
    all_instances: Annotated[
        bool, typer.Option("--all", help="Include instances not created by summon.")
    ] = False,
) -> None:
    """List rented instances and what they cost so far."""
    with client_from_secrets() as client, console.status("Loading instances..."):
        instances = client.list_instances(None if all_instances else LABEL_PREFIX)
    if not instances:
        console.print(
            "No instances." + ("" if all_instances else " (Use --all to see every instance.)")
        )
        return
    console.print(tables.instances_table(instances))
    burn = sum(i.dph_total or 0 for i in instances if i.is_running)
    console.print(f"Running cost: [bold]${burn:.3f}/hr[/]")


@vast_app.command("rent")
@friendly_errors
def vast_rent(
    offer_id: Annotated[int, typer.Argument(help="Offer id from `summon gpus search`.")],
    disk: Annotated[float, typer.Option("--disk", help="Disk GB.")] = 16.0,
    image: Annotated[str, typer.Option("--image", help="Docker image.")] = DEFAULT_IMAGE,
    label: Annotated[str | None, typer.Option("--label", help="Instance label.")] = None,
    wait: Annotated[bool, typer.Option("--wait/--no-wait", help="Wait until running.")] = True,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Skip the cost confirmation.")] = False,
) -> None:
    """Rent an offer as a bare SSH instance (for testing). Billing starts immediately."""
    prompter = QuestionaryPrompter()
    with client_from_secrets() as client:
        with console.status("Checking offer and balance..."):
            offer = client.get_offer(offer_id, disk)
            user = client.current_user()
        if offer is None:
            raise SummonError(f"Offer {offer_id} is no longer available", hint="Search again.")
        credit = user.available_credit
        hours = (
            f" (about {credit / offer.dph_total:.0f} h of credit)"
            if credit and offer.dph_total
            else ""
        )
        console.print(
            f"Renting [bold]{offer.gpu_label}[/] ({offer.vram_gib:.0f} GB) "
            f"in {offer.country or '?'} for [bold]${offer.dph_total:.3f}/hr[/]{hours}. "
            f"Image: {image}, disk {disk:.0f} GB."
        )
        if not yes and not prompter.confirm("Start billing now?", default=False):
            raise typer.Exit(code=1)

        instance_id = client.create_instance(
            offer_id,
            image=image,
            disk_gib=disk,
            label=label or f"{LABEL_PREFIX}manual-{offer_id}",
        )
        console.print(f"[green]Created instance {instance_id}.[/] Billing has started.")
        if not wait:
            console.print(
                f"Check it with: summon vast instances   Destroy: summon vast destroy {instance_id}"
            )
            return
        _wait_running(client, instance_id, prompter)


def _wait_running(client: VastClient, instance_id: int, prompter: QuestionaryPrompter) -> None:
    started = time.monotonic()
    try:
        with console.status("Waiting for the instance to start...") as status:

            def update(inst: Instance) -> None:
                elapsed = int(time.monotonic() - started)
                status.update(f"[{elapsed}s] {inst.status}: {(inst.status_msg or '').strip()[:80]}")

            inst = client.wait_until(
                instance_id,
                lambda i: i.is_running and bool(i.ssh_endpoints),
                timeout_s=20 * 60,
                on_update=update,
            )
    except (KeyboardInterrupt, SummonError) as exc:
        console.print(
            f"[yellow]Stopped waiting:[/] {exc if isinstance(exc, SummonError) else 'interrupted'}"
        )
        if prompter.confirm(f"Destroy instance {instance_id} now to stop billing?", default=True):
            client.destroy_instance(instance_id)
            console.print(f"[green]Destroyed {instance_id}.[/]")
        else:
            console.print(
                f"[yellow]Still billing.[/] Destroy later: summon vast destroy {instance_id}"
            )
        raise typer.Exit(code=1) from None

    elapsed = int(time.monotonic() - started)
    console.print(f"[green]Running[/] after {elapsed}s.")
    key_path = config.load().ssh.key_path
    for n, (host, port) in enumerate(inst.ssh_endpoints):
        label = "SSH:    " if n == 0 else "SSH alt:"
        console.print(f"{label} {shlex.join(ssh.ssh_command(host, port, key_path))}")
    console.print("[dim]SSH can take ~30 s to accept connections after start.[/]")
    console.print(f"Destroy: summon vast destroy {instance_id}")


@vast_app.command("destroy")
@friendly_errors
def vast_destroy(
    instance_id: Annotated[int, typer.Argument(help="Instance id.")],
    yes: Annotated[bool, typer.Option("--yes", "-y")] = False,
) -> None:
    """Destroy an instance: stops billing and deletes its data."""
    with client_from_secrets() as client:
        inst = client.get_instance(instance_id)
        if inst is None:
            console.print(f"Instance {instance_id} does not exist (already destroyed?).")
            return
        console.print(
            f"Instance {instance_id}: {inst.gpu_name}, {inst.status}, "
            f"${inst.dph_total or 0:.3f}/hr, ~${inst.cost_so_far:.2f} so far."
        )
        if not yes and not QuestionaryPrompter().confirm("Destroy it?", default=True):
            raise typer.Exit(code=1)
        gone = client.destroy_instance(instance_id)
    console.print(f"[green]Destroyed {instance_id}.[/]" if gone else "Already gone.")


@vast_app.command("logs")
@friendly_errors
def vast_logs(
    instance_id: Annotated[int, typer.Argument(help="Instance id.")],
    tail: Annotated[int, typer.Option("--tail", "-n")] = 100,
) -> None:
    """Print the instance's container logs."""
    with client_from_secrets() as client, console.status("Fetching logs..."):
        text = client.logs(instance_id, tail=tail)
    console.print(text.rstrip() or "[dim](no output yet)[/]", markup=False, highlight=False)
