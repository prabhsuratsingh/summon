"""Rich renderers for models (and later offers and deployments)."""

from datetime import datetime

from rich.console import Group, RenderableType
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from summon import sizing
from summon.billing import cost_so_far
from summon.core.db import PAUSED, Deployment
from summon.deploy import readiness
from summon.hub import client
from summon.hub.inspect import Access, GgufVariant, ModelDetails
from summon.hub.search import APPROX_CONTEXT, ModelSummary
from summon.providers.vast.models import Instance, Offer

CONTEXT_STEPS = (4096, 8192, 16384, 32768, 65536, 131072)

ENGINE_NAMES = {"vllm": "vLLM", "sglang": "SGLang", "ollama": "Ollama", "llamacpp": "llama.cpp"}


def human_count(n: int | None) -> str:
    if n is None:
        return "-"
    for div, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "k")):
        if n >= div:
            return f"{n / div:.1f}{suffix}"
    return str(n)


def gib(n_bytes: int | None) -> str:
    return "-" if not n_bytes else f"{n_bytes / sizing.GIB:.1f} GB"


def _gated_cell(gated: bool | str) -> str:
    return "[yellow]yes[/]" if gated else "no"


def _vram_cell(vram: float | None) -> str:
    if vram is None:
        return "-"
    tier = sizing.min_gpu_tier(vram)
    tier_text = f"{tier}" if tier else ">180"
    return f"~{vram:.0f} GB [dim]({tier_text})[/]"


def search_table(results: list[ModelSummary]) -> Table:
    table = Table(
        title="Hugging Face models",
        caption=(
            f"VRAM: rough estimate at {APPROX_CONTEXT // 1024}k context, smallest fitting GPU "
            "in brackets. GGUF assumes Q4_K_M. Run `summon models info <repo>` for exact numbers. "
            "(base) = probably a base model, going by its name: it continues text rather "
            "than chats. Pick its Instruct version to chat."
        ),
        header_style="bold",
        caption_justify="left",
    )
    table.add_column("#", justify="right", style="dim")
    table.add_column("Repo", overflow="fold", ratio=1)
    table.add_column("Params", justify="right")
    table.add_column("Format")
    table.add_column("VRAM", justify="right")
    table.add_column("Downloads", justify="right")
    table.add_column("Gated")
    for i, s in enumerate(results, 1):
        fmt = "GGUF" if s.fmt == "gguf" else (s.quant or "safetensors")
        table.add_row(
            str(i),
            s.repo_id + (" [dim](base)[/]" if s.likely_base else ""),
            human_count(s.params),
            fmt,
            _vram_cell(s.approx_vram_gib),
            human_count(s.downloads),
            _gated_cell(s.gated),
        )
    return table


def model_choice_label(s: ModelSummary) -> str:
    """One line for interactive pickers."""
    fmt = "GGUF" if s.fmt == "gguf" else (s.quant or "safetensors")
    vram = s.approx_vram_gib
    repo = s.repo_id if len(s.repo_id) <= REPO_WIDTH else s.repo_id[: REPO_WIDTH - 1] + "…"
    parts = [
        f"{repo:<{REPO_WIDTH}}",
        f"{human_count(s.params):>6}",
        f"{fmt:<6}",
        f"~{vram:.0f}GB" if vram else "   -  ",
        f"{human_count(s.downloads):>7} dl",
    ]
    if s.gated:
        parts.append("gated")
    if s.likely_base:
        parts.append("(base)")
    return "  ".join(parts)


REPO_WIDTH = 46  # keeps a picker line within a 100-column dialog


def variant_choice_label(v: GgufVariant, details: ModelDetails, context: int) -> str:
    e = sizing.estimate(v.size_bytes, context=context, arch=details.arch, params=details.params)
    shards = f"  [{len(v.files)} files]" if v.is_sharded else ""
    tier = e.min_gpu_gib
    return (
        f"{v.label:<9} {gib(v.size_bytes):>9}   needs ~{e.vram_gib:.0f} GB "
        f"({tier or '>180'} GB GPU){shards}"
    )


def _access_text(d: ModelDetails) -> Text:
    url = client.repo_url(d.repo_id)
    if d.access is Access.OK:
        return Text("ok" + (" (gated, licence accepted)" if d.gated else ""), style="green")
    if d.access is Access.NEEDS_TOKEN:
        return Text(f"gated: add a Hugging Face token (`summon init`), then accept at {url}")
    return Text(f"gated: accept the licence at {url} with your HF account", style="yellow")


def vram_table(
    weights_bytes: int, details: ModelDetails, title: str = "VRAM by context length"
) -> Table:
    table = Table(title=title, header_style="bold", title_justify="left")
    table.add_column("Context", justify="right")
    table.add_column("Weights", justify="right")
    table.add_column("KV cache", justify="right")
    table.add_column("Total VRAM", justify="right")
    table.add_column("Smallest GPU", justify="right")
    max_ctx = details.max_context or 32768
    steps = [c for c in CONTEXT_STEPS if c <= max_ctx]
    if max_ctx not in steps:
        steps.append(max_ctx)
    for ctx in steps:
        e = sizing.estimate(weights_bytes, context=ctx, arch=details.arch, params=details.params)
        tier = e.min_gpu_gib
        table.add_row(
            f"{ctx // 1024}k",
            f"{e.weights_gib:.1f} GB",
            f"{e.kv_gib:.1f} GB",
            f"{e.vram_gib:.1f} GB",
            f"{tier} GB" if tier else "multi-GPU",
        )
    return table


def _chat_text(d: ModelDetails) -> str:
    if d.chat_template is False:
        return "[yellow]no chat template[/]: base model; summon chats in transcript mode"
    if d.chat_template is None:
        return "[dim]chat template unknown (no access to the tokenizer config)[/]"
    if d.looks_base:
        return "chat template present, but it may be a base model"
    return "chat template present"


def details_view(d: ModelDetails, variant: GgufVariant | None = None) -> RenderableType:
    info = Table.grid(padding=(0, 2))
    info.add_column(style="bold")
    info.add_column()
    fmt = "GGUF" if d.fmt == "gguf" else f"safetensors ({d.quant or 'unknown dtype'})"
    if d.unsupported:
        fmt = f"[red]unsupported[/]: {d.unsupported}"
    info.add_row("Format", fmt)
    info.add_row("Parameters", human_count(d.params))
    if d.arch:
        arch_line = (
            f"{d.arch.architecture or '?'}: {d.arch.num_layers} layers, "
            f"{d.arch.num_kv_heads} KV heads x {d.arch.head_dim} dims "
            f"[dim](from {d.arch_source})[/]"
        )
        info.add_row("Architecture", arch_line)
        kv = d.arch.kv_bytes_per_token()
        info.add_row("KV cache", f"{kv / 1024:.0f} KB per token")
    else:
        info.add_row("KV cache", "[yellow]config.json not accessible; KV size is estimated[/]")
    info.add_row("Max context", f"{d.max_context:,} tokens" if d.max_context else "-")
    info.add_row("Licence", d.license or "-")
    info.add_row("Access", _access_text(d))
    if d.engines:
        info.add_row("Engines", ", ".join(ENGINE_NAMES[e] for e in d.engines))
    info.add_row("Chat", _chat_text(d))

    parts: list[RenderableType] = [info]
    if d.fmt == "safetensors" and d.weights_bytes:
        info.add_row("Download", gib(d.weights_bytes))
        parts.append(vram_table(d.weights_bytes, d))
    elif d.fmt == "gguf":
        chosen = variant or d.default_variant()
        if chosen:
            info.add_row("Variant", f"{chosen.label} ({gib(chosen.size_bytes)})")
            parts.append(vram_table(chosen.size_bytes, d, title=f"VRAM for {chosen.label}"))
        parts.append(gguf_table(d))
    return Panel(Group(*parts), title=d.repo_id, title_align="left")


def gguf_table(d: ModelDetails, context: int = 8192) -> Table:
    table = Table(
        title=f"GGUF variants (VRAM at {context // 1024}k context)",
        header_style="bold",
        title_justify="left",
    )
    table.add_column("Variant")
    table.add_column("Size", justify="right")
    table.add_column("VRAM", justify="right")
    table.add_column("Smallest GPU", justify="right")
    table.add_column("Files", justify="right")
    default = d.default_variant()
    for v in d.gguf_variants:
        e = sizing.estimate(v.size_bytes, context=context, arch=d.arch, params=d.params)
        label = (
            f"{v.label} [green](default)[/]" if default and v.label == default.label else v.label
        )
        table.add_row(
            label,
            gib(v.size_bytes),
            f"{e.vram_gib:.1f} GB",
            f"{e.min_gpu_gib} GB" if e.min_gpu_gib else "multi-GPU",
            str(len(v.files)),
        )
    return table


# --------------------------------------------------------------------------- vast


def offers_table(
    offers: list[Offer],
    *,
    interruptible: bool = False,
    title: str = "",
    download_bytes: int | None = None,
    estimates: dict[int, readiness.Estimate] | None = None,
) -> Table:
    table = Table(
        title=title or "Vast.ai offers",
        header_style="bold",
        caption=(
            "$/hr includes the disk you asked for. Down = download speed (model + image pull). "
            + (
                "Weights DL = what the host charges to download the weights (once). "
                if download_bytes
                else ""
            )
            + (
                "Ready = estimated time from renting to chatting (image + weights at this "
                "host's speed). 1st hour = setup (billed) + 1 h of chat + download fees; "
                "offers are sorted by it. "
                if estimates
                else ""
            )
            + (
                "Interruptible: summon bids just above the minimum; you can be outbid."
                if interruptible
                else ""
            )
        ),
        caption_justify="left",
    )
    table.add_column("#", justify="right", style="dim")
    table.add_column("Offer", justify="right", style="dim")
    table.add_column("GPU", overflow="fold")
    table.add_column("VRAM", justify="right")
    table.add_column("$/hr", justify="right", style="bold")
    table.add_column("Reliab.", justify="right")
    table.add_column("Down", justify="right")
    if download_bytes:
        table.add_column("Weights DL", justify="right")
    if estimates:
        table.add_column("Ready", justify="right")
        table.add_column("1st hour", justify="right", style="bold")
    table.add_column("CUDA", justify="right")
    table.add_column("Where")
    for i, o in enumerate(offers, 1):
        price = o.bid_dph_total() if interruptible else o.dph_total
        rel = o.reliability_score
        cells = [
            str(i),
            str(o.id),
            o.gpu_label,
            f"{o.vram_gib:.0f} GB" + (f" x{o.num_gpus}" if o.num_gpus > 1 else ""),
            f"${price:.3f}",
            f"{rel:.1%}" if rel is not None else "-",
            f"{o.inet_down:.0f} Mbps" if o.inet_down else "-",
        ]
        if download_bytes:
            dl = o.download_cost(download_bytes)
            cells.append(f"[yellow]${dl:.2f}[/]" if dl >= 0.10 else f"${dl:.2f}")
        if estimates:
            e = estimates.get(o.id)
            cells += (
                [f"~{readiness.human_duration(e.setup_s)}", f"${e.first_hour_cost:.2f}"]
                if e
                else ["-", "-"]
            )
        cells += [f"{o.cuda_max_good:g}" if o.cuda_max_good else "-", o.country or "-"]
        table.add_row(*cells)
    return table


def offer_choice_label(
    o: Offer, interruptible: bool = False, estimate: readiness.Estimate | None = None
) -> str:
    price = o.bid_dph_total() if interruptible else o.dph_total
    rel = o.reliability_score
    ready = f"  ready ~{readiness.human_duration(estimate.setup_s):>7}" if estimate else ""
    return (
        f"{o.gpu_label:<20} {o.vram_gib:>4.0f} GB  ${price:>6.3f}/hr  "
        f"{(f'{rel:.1%}' if rel is not None else '-'):>6}  "
        f"{(f'{o.inet_down:.0f}' if o.inet_down else '-'):>5} Mbps  {o.country or '-'}{ready}"
    )


def _status_cell(inst: Instance) -> str:
    color = {"running": "green", "loading": "yellow", "exited": "red"}.get(inst.status, "white")
    return f"[{color}]{inst.status}[/]"


def instances_table(instances: list[Instance]) -> Table:
    table = Table(title="Vast.ai instances", header_style="bold")
    table.add_column("ID", justify="right")
    table.add_column("Label", overflow="fold")
    table.add_column("GPU")
    table.add_column("Status")
    table.add_column("$/hr", justify="right")
    table.add_column("Uptime", justify="right")
    table.add_column("Cost so far", justify="right")
    table.add_column("SSH", overflow="fold")
    for inst in instances:
        gpu = f"{inst.num_gpus}x {inst.gpu_name}" if (inst.num_gpus or 1) > 1 else inst.gpu_name
        ssh = f"{inst.ssh_host}:{inst.ssh_port}" if inst.ssh_host and inst.ssh_port else "-"
        table.add_row(
            str(inst.id),
            inst.label or "-",
            gpu or "-",
            _status_cell(inst),
            f"${inst.dph_total:.3f}" if inst.dph_total else "-",
            f"{inst.uptime_hours:.1f} h",
            f"${inst.cost_so_far:.2f}",
            ssh,
        )
    return table


def deployments_table(rows: list[tuple[Deployment, Instance | None]]) -> Table:
    """Local deployments joined with their live Vast instance (None if not found)."""
    table = Table(title="Deployments", header_style="bold")
    table.add_column("Name", overflow="fold")
    table.add_column("Model", overflow="fold")
    table.add_column("Engine")
    table.add_column("GPU")
    table.add_column("Status")
    table.add_column("$/hr", justify="right")
    table.add_column("Uptime", justify="right")
    table.add_column("Cost so far", justify="right")
    for dep, inst in rows:
        status = dep.status.replace("_", " ")
        if inst is not None and dep.is_active and not inst.is_running:
            status += f" ({inst.status}{', outbid?' if dep.interruptible else ''})"
        color = _status_color(dep)
        live = inst is not None and dep.is_active
        paused = dep.status == PAUSED
        price = dep.storage_dph if paused else dep.dph
        table.add_row(
            dep.name,
            dep.model_id,
            ENGINE_NAMES.get(dep.engine, dep.engine),
            (dep.gpu_name or "-") + (" [dim](bid)[/]" if dep.interruptible else ""),
            f"[{color}]{status}[/]",
            (f"${price:.3f}" + (" disk" if paused else "")) if price else "-",
            f"{inst.uptime_hours:.1f} h" if live and inst and not paused else "-",
            f"${cost_so_far(dep, inst):.2f}"
            if live
            else (f"${dep.cost_usd:.2f}" if dep.cost_usd is not None else "-"),
        )
    return table


def _status_color(dep: Deployment) -> str:
    if dep.status == "ready":
        return "green"
    if dep.status == PAUSED:
        return "cyan"
    return "yellow" if dep.is_active else "dim"


def _local_time(iso: str | None) -> str:
    if not iso:
        return "-"
    return datetime.fromisoformat(iso).astimezone().strftime("%Y-%m-%d %H:%M")


def deployment_view(dep: Deployment, inst: Instance | None) -> Table:
    """One deployment in detail (``summon status``)."""
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="bold")
    grid.add_column(overflow="fold")
    color = _status_color(dep)
    model = dep.model_id + (f" ({dep.model_file})" if dep.model_file else "")
    pricing = ", interruptible" if dep.interruptible else ""
    live = inst is not None and dep.is_active
    rows = [
        ("Name", dep.name),
        ("Status", f"[{color}]{dep.status.replace('_', ' ')}[/]"),
        ("Model", model),
        ("Engine", f"{ENGINE_NAMES.get(dep.engine, dep.engine)}, {dep.context:,} tokens context"),
        (
            "GPU",
            (dep.gpu_name or "-") + (f" (${dep.dph:.3f}/hr{pricing})" if dep.dph else pricing),
        ),
        (
            "Instance",
            "-"
            if dep.instance_id is None
            else str(dep.instance_id) + (f", Vast says {inst.status}" if live and inst else ""),
        ),
        ("Created", _local_time(dep.created_at)),
        ("Ready", _local_time(dep.ready_at)),
    ]
    if dep.status == PAUSED:
        disk = f"~${dep.storage_dph:.3f}/hr" if dep.storage_dph is not None else "disk only"
        rows.append(("Paused", f"since {_local_time(dep.paused_at)}, {disk} while paused"))
    if live and inst:
        rows.append(("Cost so far", f"${cost_so_far(dep, inst):.2f}"))
    elif dep.cost_usd is not None:
        rows.append(("Cost", f"≈ ${dep.cost_usd:.2f}"))
    if dep.destroyed_at:
        rows.append(("Ended", _local_time(dep.destroyed_at)))
    if dep.error:
        rows.append(("Error", f"[red]{dep.error}[/]"))
    if live and inst and not inst.is_running and dep.interruptible:
        rows.append(("Note", "[yellow]Stopped: probably outbid. The disk still bills.[/]"))
    if dep.status == "ready":
        rows.append(
            (
                "Next",
                f"summon chat {dep.name}   ·   summon pause {dep.name}"
                f"   ·   summon destroy {dep.name}",
            )
        )
    elif dep.status == PAUSED:
        rows.append(("Next", f"summon resume {dep.name}   ·   summon destroy {dep.name}"))
    for key, value in rows:
        grid.add_row(key, value)
    return grid
