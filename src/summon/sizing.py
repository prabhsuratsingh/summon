"""GPU memory (VRAM) and disk estimates for serving a model.

The model (explained in the companion doc, section 3):

    vram = (weights x 1.1  +  kv_cache  +  overhead) / memory_fraction

* weights: real file size of the weights that get loaded.
* x 1.1: activations and temporary buffers that scale with the model.
* kv_cache: bytes per token x context length x concurrent sequences.
* overhead: CUDA context and engine buffers (~2 GB).
* memory_fraction: engines claim only part of VRAM (vLLM default 0.9).

All sizes are in GiB (2^30 bytes), which is how GPU memory is actually sized:
an "RTX 4090 24GB" has 24 GiB. We label them "GB" in the UI, as vendors do.
"""

from dataclasses import dataclass

GIB = 1024**3

ACTIVATION_FACTOR = 1.1
OVERHEAD_GIB = 2.0
DEFAULT_MEM_FRACTION = 0.90
KV_DTYPE_BYTES = 2  # fp16/bf16 KV cache

# When a model's config.json is unavailable we cannot compute the KV cache exactly.
# Modern GQA models use 7-16 KiB per token per billion parameters (Qwen2.5-7B: 7.4,
# Llama-3.1-8B: 16, Mistral-7B: 18). 32 KiB stays on the safe side for all of them.
FALLBACK_KV_BYTES_PER_TOKEN_PER_BPARAM = 32 * 1024

# Common single-GPU VRAM sizes on Vast.ai, in GiB.
GPU_TIERS_GIB = (8, 10, 12, 16, 20, 24, 32, 40, 48, 80, 94, 96, 141, 180)

# Rough bytes per parameter, for quick estimates in search results only.
APPROX_BYTES_PER_PARAM = {
    "F32": 4.0,
    "BF16": 2.0,
    "F16": 2.0,
    "FP8": 1.05,
    "FP4": 0.6,
    "INT8": 1.05,
    "AWQ": 0.6,
    "GPTQ": 0.6,
    "BNB": 0.6,
    "GGUF": 0.6,  # assumes a ~4.8 bits/weight file such as Q4_K_M
}


@dataclass(frozen=True)
class ArchConfig:
    """The parts of a model's ``config.json`` that decide KV-cache size."""

    num_layers: int
    num_kv_heads: int
    head_dim: int
    max_context: int | None = None
    architecture: str | None = None
    num_heads: int | None = None  # attention heads: tensor parallelism must divide them

    def kv_bytes_per_token(self, dtype_bytes: int = KV_DTYPE_BYTES) -> int:
        # 2 = one key + one value vector per layer per KV head
        return 2 * self.num_layers * self.num_kv_heads * self.head_dim * dtype_bytes


@dataclass(frozen=True)
class Estimate:
    weights_gib: float
    kv_gib: float
    overhead_gib: float
    vram_gib: float  # GPU memory needed in total, after the engine's memory fraction
    context: int
    concurrency: int
    kv_is_estimate: bool

    @property
    def min_gpu_gib(self) -> int | None:
        return min_gpu_tier(self.vram_gib)


def kv_bytes_per_token(arch: ArchConfig | None, params: int | None) -> tuple[int, bool]:
    """``(bytes, is_estimate)``. Exact from the architecture, else a conservative guess."""
    if arch is not None:
        return arch.kv_bytes_per_token(), False
    billions = (params or 7e9) / 1e9
    return int(billions * FALLBACK_KV_BYTES_PER_TOKEN_PER_BPARAM), True


def estimate(
    weights_bytes: int,
    *,
    context: int,
    arch: ArchConfig | None = None,
    params: int | None = None,
    concurrency: int = 1,
    mem_fraction: float = DEFAULT_MEM_FRACTION,
) -> Estimate:
    per_token, guessed = kv_bytes_per_token(arch, params)
    weights = weights_bytes / GIB
    kv = per_token * context * concurrency / GIB
    vram = (weights * ACTIVATION_FACTOR + kv + OVERHEAD_GIB) / mem_fraction
    return Estimate(
        weights_gib=weights,
        kv_gib=kv,
        overhead_gib=OVERHEAD_GIB,
        vram_gib=vram,
        context=context,
        concurrency=concurrency,
        kv_is_estimate=guessed,
    )


def per_gpu_vram_gib(
    e: Estimate, num_gpus: int, mem_fraction: float = DEFAULT_MEM_FRACTION
) -> float:
    """VRAM each GPU needs when weights and KV cache are split across ``num_gpus``
    (tensor parallelism); the overhead is paid on every GPU."""
    if num_gpus <= 1:
        return e.vram_gib
    shared = e.weights_gib * ACTIVATION_FACTOR + e.kv_gib
    return (shared / num_gpus + e.overhead_gib) / mem_fraction


def max_context(
    vram_gib: float,
    weights_bytes: int,
    *,
    arch: ArchConfig | None = None,
    params: int | None = None,
    concurrency: int = 1,
    mem_fraction: float = DEFAULT_MEM_FRACTION,
    step: int = 1024,
) -> int:
    """Largest context (multiple of ``step``) that fits in ``vram_gib``; 0 if the weights don't.

    Capped at the model's own maximum when known.
    """
    per_token, _ = kv_bytes_per_token(arch, params)
    usable = vram_gib * mem_fraction - weights_bytes / GIB * ACTIVATION_FACTOR - OVERHEAD_GIB
    if usable <= 0 or per_token <= 0:
        return 0
    tokens = int(usable * GIB / (per_token * concurrency))
    if arch and arch.max_context:
        tokens = min(tokens, arch.max_context)
    return (tokens // step) * step


def min_gpu_tier(vram_gib: float) -> int | None:
    """Smallest common single-GPU size that fits, or None if none does."""
    return next((tier for tier in GPU_TIERS_GIB if tier >= vram_gib), None)


def default_context(model_max: int | None, cap: int = 16384) -> int:
    """A sensible starting context for chat: the model's max, capped at ``cap``."""
    return min(model_max, cap) if model_max else min(8192, cap)


def disk_gib(weights_bytes: int, image_gib: float = 0.0) -> float:
    """Instance disk needed: weights with headroom + engine image + 10 GiB scratch."""
    return weights_bytes / GIB * 1.2 + image_gib + 10.0


def approx_weights_bytes(params: int | None, quant: str | None) -> int | None:
    """Rough weight size from parameter count and quantization label (search results only)."""
    if not params:
        return None
    per_param = APPROX_BYTES_PER_PARAM.get((quant or "BF16").upper(), 2.0)
    return int(params * per_param)
