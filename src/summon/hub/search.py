"""Searching Hugging Face for text-generation models."""

from dataclasses import dataclass
from datetime import datetime

import httpx2
from huggingface_hub import HfApi
from huggingface_hub.errors import HfHubHTTPError

from summon import sizing
from summon.core.errors import ServiceError
from summon.hub import client
from summon.hub.formats import Format, detect_quant, is_instruct, unsupported_reason

_EXPAND = ["downloads", "likes", "gated", "safetensors", "gguf", "tags", "lastModified"]
APPROX_CONTEXT = 8192  # context used for the quick VRAM column


@dataclass(frozen=True)
class ModelSummary:
    repo_id: str
    downloads: int
    likes: int
    gated: bool | str  # False, "auto" or "manual"
    params: int | None
    fmt: Format
    quant: str | None
    tags: tuple[str, ...]
    last_modified: datetime | None
    unsupported: str | None = None

    @property
    def is_gated(self) -> bool:
        return bool(self.gated)

    @property
    def approx_vram_gib(self) -> float | None:
        """Quick estimate at 8k context; ``models info`` computes the real figure."""
        weights = sizing.approx_weights_bytes(
            self.params, "GGUF" if self.fmt == "gguf" else self.quant
        )
        if weights is None:
            return None
        return sizing.estimate(weights, context=APPROX_CONTEXT, params=self.params).vram_gib


def _to_summary(m: object) -> ModelSummary:
    repo_id: str = getattr(m, "id")  # noqa: B009 - ModelInfo attributes are optional
    tags = tuple(getattr(m, "tags", None) or ())
    st = getattr(m, "safetensors", None)
    gguf = getattr(m, "gguf", None)
    unsupported = unsupported_reason(repo_id, tags)

    fmt: Format
    if unsupported:
        fmt = "unsupported"
    elif gguf or "gguf" in tags:
        fmt = "gguf"
    elif st is not None:
        fmt = "safetensors"
    else:
        fmt = "unsupported"
        unsupported = "no safetensors or GGUF weights"

    if fmt == "gguf":
        params = (gguf or {}).get("total")
        quant: str | None = "GGUF"
    else:
        params = getattr(st, "total", None) if st else None
        dtypes = (getattr(st, "parameters", None) or {}).keys() if st else ()
        quant = detect_quant(repo_id, tags, dtypes)

    return ModelSummary(
        repo_id=repo_id,
        downloads=getattr(m, "downloads", None) or 0,
        likes=getattr(m, "likes", None) or 0,
        gated=getattr(m, "gated", False) or False,
        params=params,
        fmt=fmt,
        quant=quant,
        tags=tags,
        last_modified=getattr(m, "last_modified", None),
        unsupported=unsupported,
    )


def search_models(
    query: str,
    *,
    limit: int = 20,
    gguf_only: bool = False,
    instruct_only: bool = True,
    include_gated: bool = True,
    include_unsupported: bool = False,
    api: HfApi | None = None,
) -> list[ModelSummary]:
    """Most-downloaded text-generation models matching ``query``.

    Filters run client-side, so we over-fetch to still fill ``limit`` rows.
    """
    hf = api or client.api()
    try:
        raw = hf.list_models(
            search=query or None,
            pipeline_tag="text-generation",
            filter="gguf" if gguf_only else None,
            sort="downloads",
            limit=limit * 4,
            expand=_EXPAND,  # type: ignore[arg-type]
        )
        results: list[ModelSummary] = []
        for m in raw:
            s = _to_summary(m)
            if instruct_only and not is_instruct(s.repo_id, s.tags):
                continue
            if not include_gated and s.is_gated:
                continue
            if not include_unsupported and s.unsupported:
                continue
            results.append(s)
            if len(results) >= limit:
                break
        return results
    except (HfHubHTTPError, httpx2.HTTPError) as exc:
        raise ServiceError("Hugging Face search failed", hint=str(exc)) from exc
