"""Known engines and which of them can serve a given model."""

from summon.core.errors import SummonError
from summon.engines.base import Compat, Engine
from summon.engines.vllm import VllmEngine
from summon.hub.inspect import ModelDetails

ENGINES: dict[str, Engine] = {"vllm": VllmEngine()}

# Shown in the wizard so users know what is coming.
PLANNED = {"sglang": "SGLang", "ollama": "Ollama", "llamacpp": "llama.cpp"}


def get(name: str) -> Engine:
    try:
        return ENGINES[name]
    except KeyError:
        if name in PLANNED:
            raise SummonError(
                f"{PLANNED[name]} support arrives in Phase 7", hint="Use --engine vllm for now."
            ) from None
        raise SummonError(f"Unknown engine '{name}'", hint="Available: vllm") from None


def compatible(details: ModelDetails) -> list[tuple[Engine, Compat]]:
    """Every known engine with its verdict for this model, usable ones first."""
    verdicts = [(engine, engine.compatibility(details)) for engine in ENGINES.values()]
    return sorted(verdicts, key=lambda pair: not pair[1].ok)


def min_compute_cap(engine: Engine, details: ModelDetails) -> int:
    custom = getattr(engine, "min_compute_cap_for", None)
    return int(custom(details)) if callable(custom) else engine.min_compute_cap
