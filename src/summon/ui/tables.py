"""Rich renderers for models (and later offers and deployments)."""

from rich.console import Group, RenderableType
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from summon import sizing
from summon.hub import client
from summon.hub.inspect import Access, GgufVariant, ModelDetails
from summon.hub.search import APPROX_CONTEXT, ModelSummary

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
            "in brackets. GGUF assumes Q4_K_M. Run `summon models info <repo>` for exact numbers."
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
            s.repo_id,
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
    parts = [
        f"{s.repo_id:<48}",
        f"{human_count(s.params):>6}",
        f"{fmt:<6}",
        f"~{vram:.0f}GB" if vram else "   -  ",
        f"{human_count(s.downloads):>7} dl",
    ]
    if s.gated:
        parts.append("gated")
    return "  ".join(parts)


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
