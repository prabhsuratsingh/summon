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
