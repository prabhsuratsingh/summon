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

_EXPAND = [
    "downloads",
    "likes",
    "gated",
    "safetensors",
    "gguf",
    "tags",
    "lastModified",
    "pipeline_tag",
]
APPROX_CONTEXT = 8192  # context used for the quick VRAM column
OVERFETCH = 6  # filters run client-side; fetch this many times ``limit``

# Models the engines can chat with. Newer chat models are often tagged image-text-to-text
# or any-to-any (they also take images; the engines serve them as text chat), and many
# GGUF repos carry no pipeline tag at all. Measured 2026-11-29: a text-generation-only
# search hid 35 of the top 60 "qwen3" results (Qwen3.8), most of Gemma 4, GLM-5.3-Flash,
# Kimi-K3 and mistralai/Mistral-7B-Instruct-v0.3 (untagged).
CHAT_PIPELINES = {"text-generation", "image-text-to-text", "any-to-any", None}
# Untagged or image-tagged repos that are clearly not chat models, by name (DeepSeek-OCR).
_NOT_CHAT_WORDS = ("embed", "rerank", "asr", "tts", "ocr", "whisper", "diariz", "classifier")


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
    pipeline: str | None = None

    @property
    def is_gated(self) -> bool:
        return bool(self.gated)

    @property
    def likely_base(self) -> bool:
        """No sign of chat tuning in the name or tags. Only a hint: plenty of chat models
        (DeepSeek-V3.2, gpt-oss) carry no such word, so these are marked, not hidden."""
        return not is_instruct(self.repo_id, self.tags)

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
    else:
        # Without Hugging Face's safetensors summary (missing for some large repos, e.g.
        # nvidia/Kimi-K2.6-NVFP4) the size is unknown; inspecting the repo decides later.
        fmt = "safetensors"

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
        pipeline=getattr(m, "pipeline_tag", None),
    )


def chat_capable(s: ModelSummary) -> bool:
    if s.pipeline not in CHAT_PIPELINES:
        return False
    if s.pipeline == "text-generation":
        return True
    # untagged or image-capable: rule out OCR, embedding, speech... models by name
    name = s.repo_id.lower()
    return not any(word in name for word in _NOT_CHAT_WORDS)


def search_models(
    query: str,
    *,
    limit: int = 20,
    gguf_only: bool = False,
    instruct_only: bool = False,
    include_gated: bool = True,
    include_unsupported: bool = False,
    api: HfApi | None = None,
) -> list[ModelSummary]:
    """Most-downloaded chat-capable models matching ``query``.

    Hugging Face filters by one pipeline tag at a time, and chat models carry several (or
    none), so the pipeline filter runs client-side too; we over-fetch to fill ``limit``.
    """
    hf = api or client.api()
    try:
        raw = hf.list_models(
            search=query or None,
            filter="gguf" if gguf_only else None,
            sort="downloads",
            limit=limit * OVERFETCH,
            expand=_EXPAND,  # type: ignore[arg-type]
        )
        results: list[ModelSummary] = []
        for m in raw:
            s = _to_summary(m)
            if not chat_capable(s):
                continue
            if instruct_only and s.likely_base:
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
