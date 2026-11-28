"""Known engines and which of them can serve a given model.

Order matters: within each format the first usable engine is the recommendation
(vLLM for safetensors, llama.cpp for GGUF).
"""

from summon.core.errors import SummonError
from summon.engines.base import Compat, Engine
from summon.engines.llamacpp import LlamaCppEngine
from summon.engines.ollama import OllamaEngine
from summon.engines.sglang import SglangEngine
from summon.engines.vllm import VllmEngine
from summon.hub.inspect import GgufVariant, ModelDetails

ENGINES: dict[str, Engine] = {
    "vllm": VllmEngine(),
    "sglang": SglangEngine(),
    "llamacpp": LlamaCppEngine(),
    "ollama": OllamaEngine(),
}
ALIASES = {"llama.cpp": "llamacpp", "llama-cpp": "llamacpp", "llama": "llamacpp"}


def get(name: str) -> Engine:
    key = ALIASES.get(name.lower(), name.lower())
    try:
        return ENGINES[key]
    except KeyError:
        raise SummonError(
            f"Unknown engine '{name}'", hint=f"Available: {', '.join(ENGINES)}"
        ) from None


def compatible(details: ModelDetails) -> list[tuple[Engine, Compat]]:
    """Every engine with its verdict for this model; usable ones first, in preference order."""
    verdicts = [(engine, engine.compatibility(details)) for engine in ENGINES.values()]
    return sorted(verdicts, key=lambda pair: not pair[1].ok)


def variant_compatibility(engine: Engine, variant: GgufVariant | None) -> Compat:
    """Per-file limits (Ollama cannot load split GGUFs)."""
    if variant is not None and variant.is_sharded and engine.name == "ollama":
        return Compat(
            False,
            f"{variant.label} is split into {len(variant.files)} files, which Ollama cannot "
            "load; use llama.cpp or a smaller quantization.",
        )
    return Compat(True)


def min_compute_cap(engine: Engine, details: ModelDetails) -> int:
    return engine.min_compute_cap_for(details)


TP_ENGINES = ("vllm", "sglang")  # split each layer across GPUs (tensor parallelism)
GPU_COUNTS = (2, 4, 8)  # what Vast machines come with


def multi_gpu_problem(engine: Engine, details: ModelDetails, num_gpus: int) -> str | None:
    """Why ``engine`` cannot split this model across ``num_gpus`` GPUs, or None.

    vLLM and SGLang divide every layer's attention heads between the GPUs, so the head
    counts must divide evenly. llama.cpp and Ollama give each GPU whole layers instead,
    which works with any count.
    """
    if num_gpus <= 1 or engine.name not in TP_ENGINES:
        return None
    arch = details.arch
    if arch is None or arch.num_heads is None:
        return None  # unknown; the engine itself will say so if it cannot
    if arch.num_heads % num_gpus:
        return f"its {arch.num_heads} attention heads do not split across {num_gpus} GPUs"
    kv = arch.num_kv_heads
    if (kv % num_gpus) if kv >= num_gpus else (num_gpus % kv):
        return f"its {kv} key/value heads do not split across {num_gpus} GPUs"
    return None


def gpu_counts(engine: Engine, details: ModelDetails) -> list[int]:
    """GPU counts (above one) this engine can split this model across."""
    return [n for n in GPU_COUNTS if multi_gpu_problem(engine, details, n) is None]
