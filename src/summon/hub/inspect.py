"""Detailed model inspection: exact weight sizes, architecture, GGUF variants, access."""

import json
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import httpx
import httpx2
from huggingface_hub import HfApi
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError

from summon.core.errors import ServiceError, SummonError
from summon.hub import client
from summon.hub.formats import (
    Format,
    detect_quant,
    gguf_label,
    suggested_engines,
    unsupported_reason,
)
from summon.sizing import ArchConfig


class Access(StrEnum):
    OK = "ok"
    NEEDS_ACCEPTANCE = "needs_acceptance"  # gated: accept the licence on the website
    NEEDS_TOKEN = "needs_token"  # gated and no HF token configured


@dataclass(frozen=True)
class GgufVariant:
    label: str  # e.g. "Q4_K_M"
    files: tuple[str, ...]  # one file, or several shards
    size_bytes: int

    @property
    def is_sharded(self) -> bool:
        return len(self.files) > 1


@dataclass
class ModelDetails:
    repo_id: str
    fmt: Format
    quant: str | None
    params: int | None
    gated: bool | str
    access: Access
    license: str | None
    base_model: str | None
    weights_bytes: int | None  # safetensors repos; GGUF size depends on the chosen variant
    gguf_variants: list[GgufVariant] = field(default_factory=list)
    arch: ArchConfig | None = None
    arch_source: str | None = None  # where `arch` came from
    max_context: int | None = None
    unsupported: str | None = None
    # Weight files no engine loads that a plain "*.safetensors" download still fetches
    # (as glob patterns), with their total size. See duplicate_weights().
    skip_patterns: list[str] = field(default_factory=list)
    skip_bytes: int = 0

    @property
    def engines(self) -> list[str]:
        return suggested_engines(self.fmt)

    def variant(self, label: str) -> GgufVariant:
        for v in self.gguf_variants:
            if v.label.upper() == label.upper():
                return v
        known = ", ".join(v.label for v in self.gguf_variants)
        raise SummonError(f"No GGUF variant '{label}' in {self.repo_id}", hint=f"Choose: {known}")

    def default_variant(self) -> GgufVariant | None:
        """Q4_K_M if present (the usual sweet spot), else the largest file under 8 bits."""
        if not self.gguf_variants:
            return None
        for preferred in ("Q4_K_M", "Q4_K_L", "Q5_K_M", "Q4_K_S"):
            for v in self.gguf_variants:
                if v.label == preferred:
                    return v
        return self.gguf_variants[len(self.gguf_variants) // 2]


# --------------------------------------------------------------------------- helpers


def parse_arch(cfg: dict[str, Any]) -> ArchConfig | None:
    """Extract KV-cache-relevant fields; multimodal configs nest them in ``text_config``."""
    text = {**cfg, **(cfg.get("text_config") or {})}
    layers = text.get("num_hidden_layers") or text.get("n_layer") or text.get("num_layers")
    heads = text.get("num_attention_heads") or text.get("n_head")
    if not layers or not heads:
        return None
    kv_heads = text.get("num_key_value_heads") or heads
    head_dim = text.get("head_dim") or (
        text["hidden_size"] // heads if text.get("hidden_size") else None
    )
    if not head_dim:
        return None
    max_ctx = (
        text.get("max_position_embeddings") or text.get("max_seq_len") or text.get("n_positions")
    )
    archs = cfg.get("architectures") or text.get("architectures") or [None]
    return ArchConfig(
        num_layers=int(layers),
        num_kv_heads=int(kv_heads),
        head_dim=int(head_dim),
        max_context=int(max_ctx) if max_ctx else None,
        architecture=archs[0],
        num_heads=int(heads),
    )


def fetch_config(
    repo_id: str, hf_token: str | None, http: httpx.Client | None = None
) -> dict[str, Any] | None:
    """``config.json`` straight over HTTP (no cache writes). None if missing or not accessible."""
    url = f"{client.HF_ENDPOINT}/{repo_id}/resolve/main/config.json"
    headers = {"Authorization": f"Bearer {hf_token}"} if hf_token else {}
    owns = http is None
    session = http or httpx.Client(timeout=20.0, follow_redirects=True)
    try:
        response = session.get(url, headers=headers)
    except httpx.HTTPError as exc:
        raise ServiceError("Could not reach Hugging Face", hint=str(exc)) from exc
    finally:
        if owns:
            session.close()
    if response.status_code != 200:
        return None
    try:
        data = response.json()
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def group_gguf(files: list[tuple[str, int]]) -> list[GgufVariant]:
    """Group GGUF files by quantization label, merging shards; sorted by size."""
    groups: dict[str, list[tuple[str, int]]] = {}
    for name, size in files:
        base = name.rsplit("/", 1)[-1].lower()
        if not base.endswith(".gguf") or base.startswith("mmproj"):
            continue
        label = gguf_label(name)
        if label is None:
            continue
        groups.setdefault(label, []).append((name, size))
    variants = [
        GgufVariant(
            label=label,
            files=tuple(sorted(n for n, _ in entries)),
            size_bytes=sum(s for _, s in entries),
        )
        for label, entries in groups.items()
    ]
    return sorted(variants, key=lambda v: v.size_bytes)


def safetensors_weight_bytes(files: list[tuple[str, int]]) -> int | None:
    """Total of top-level ``.safetensors`` files, skipping duplicate ``consolidated`` copies."""
    top = [(n, s) for n, s in files if "/" not in n and n.endswith(".safetensors")]
    shards = [(n, s) for n, s in top if not n.startswith("consolidated")]
    chosen = shards or top
    return sum(s for _, s in chosen) or None


def duplicate_weights(files: list[tuple[str, int]]) -> tuple[list[str], int]:
    """Weight copies a ``*.safetensors`` download would fetch but no engine loads:
    Mistral-format ``consolidated*.safetensors`` next to the HF shards, and safetensors
    in subfolders (``original/``, alternative variants). Returns ``(glob patterns, bytes)``.
    SGLang downloads these (vLLM reads the shard index first and does not)."""
    top = [n for n, _ in files if "/" not in n and n.endswith(".safetensors")]
    shards = [n for n in top if not n.startswith("consolidated")]
    patterns: list[str] = []
    skipped = 0
    if shards and len(shards) < len(top):
        patterns.append("consolidated*.safetensors")
        skipped += sum(s for n, s in files if "/" not in n and n.startswith("consolidated"))
    if top:
        dirs = sorted(
            {n.split("/", 1)[0] for n, _ in files if "/" in n and n.endswith(".safetensors")}
        )
        patterns += [f"{d}/*" for d in dirs]
        skipped += sum(s for n, s in files if "/" in n and n.split("/", 1)[0] in dirs)
    return patterns, skipped


def check_access(repo_id: str, hf_token: str | None, api: HfApi) -> Access:
    try:
        api.auth_check(repo_id, token=hf_token)
    except GatedRepoError:
        return Access.NEEDS_ACCEPTANCE if hf_token else Access.NEEDS_TOKEN
    return Access.OK


def _base_model(card_data: Any) -> str | None:
    if not card_data:
        return None
    base = card_data.get("base_model")
    if isinstance(base, list):
        base = base[0] if base else None
    return str(base) if base else None


# --------------------------------------------------------------------------- entry point


def inspect_model(
    repo_id: str,
    *,
    api: HfApi | None = None,
    hf_token: str | None = None,
    http: httpx.Client | None = None,
) -> ModelDetails:
    hf_token = hf_token if hf_token is not None else client.token()
    hf = api or client.api(hf_token)
    try:
        info = hf.model_info(repo_id, files_metadata=True)
    except RepositoryNotFoundError as exc:
        raise SummonError(
            f"Model '{repo_id}' not found on Hugging Face",
            hint="Check the spelling, or use `summon models search`.",
        ) from exc
    except (HfHubHTTPError, httpx2.HTTPError) as exc:
        raise ServiceError(f"Could not load {repo_id} from Hugging Face", hint=str(exc)) from exc

    tags = list(info.tags or [])
    files = [(s.rfilename, s.size or 0) for s in (info.siblings or [])]
    card = info.card_data
    license_ = card.get("license") if card else None
    base = _base_model(card)
    unsupported = unsupported_reason(repo_id, tags)
    variants = group_gguf(files)

    fmt: Format
    if unsupported:
        fmt = "unsupported"
    elif variants:
        fmt = "gguf"
    elif info.safetensors is not None or safetensors_weight_bytes(files):
        fmt = "safetensors"
    else:
        fmt, unsupported = "unsupported", "no safetensors or GGUF weights"

    access = check_access(repo_id, hf_token, hf) if info.gated else Access.OK

    if fmt == "gguf":
        gguf_meta = info.gguf or {}
        params = gguf_meta.get("total")
        quant: str | None = "GGUF"
        weights = None
        gguf_ctx = gguf_meta.get("context_length")
    else:
        st = info.safetensors
        params = st.total if st else None
        quant = detect_quant(repo_id, tags, (st.parameters or {}).keys() if st else ())
        weights = safetensors_weight_bytes(files)
        gguf_ctx = None
    skip_patterns, skip_bytes = duplicate_weights(files) if fmt == "safetensors" else ([], 0)

    # Architecture: this repo's config.json, else the base model's (GGUF repos rarely ship one).
    arch, arch_source = None, None
    if access is Access.OK:
        cfg = fetch_config(repo_id, hf_token, http)
        if cfg and (arch := parse_arch(cfg)):
            arch_source = "config.json"
    if arch is None and base and base != repo_id:
        cfg = fetch_config(base, hf_token, http)
        if cfg and (arch := parse_arch(cfg)):
            arch_source = f"base model {base}"

    max_ctx = gguf_ctx or (arch.max_context if arch else None)

    return ModelDetails(
        repo_id=repo_id,
        fmt=fmt,
        quant=quant,
        params=params,
        gated=info.gated or False,
        access=access,
        license=str(license_) if license_ else None,
        base_model=base,
        weights_bytes=weights,
        gguf_variants=variants,
        arch=arch,
        arch_source=arch_source,
        max_context=max_ctx,
        unsupported=unsupported,
        skip_patterns=skip_patterns,
        skip_bytes=skip_bytes,
    )
