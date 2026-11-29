"""Ollama: the simplest way to run a GGUF model.

Image facts (``ollama/ollama:0.40.19``, checked from its registry config): 3.4 GB compressed,
entrypoint ``/bin/ollama serve``, ships its own CUDA runtime (works on older drivers).

Ollama pulls GGUF files straight from Hugging Face (``hf.co/<repo>:<quant>``), but it
cannot use an HF token (gated repos) or load split (multi-file) GGUFs. It has no API key
of its own; like every engine here it listens on 127.0.0.1 and is reached only through
the SSH tunnel. The served model name is the pull name, e.g. ``hf.co/org/repo:Q4_K_M``.
"""

import re
import shlex

from summon.engines.base import (
    COMMON_FAILURES,
    Compat,
    DeploySpec,
    Failure,
    Phase,
    _f,
    match_failure,
    render_onstart,
)
from summon.hub.inspect import ModelDetails

MODEL_DIR = "/workspace/ollama"

_PHASES: tuple[tuple[re.Pattern[str], Phase], ...] = (
    (
        re.compile(r"verifying sha256|writing manifest|^success|llama runner|starting runner"),
        Phase.LOADING,
    ),
    (re.compile(r"pulling manifest|pulling [0-9a-f]{6,}"), Phase.DOWNLOADING),
)

_FAILURES: tuple[Failure, ...] = (
    _f(
        r"pull model manifest: file does not exist|manifest unknown|not found",
        "Ollama could not find that GGUF quantization on Hugging Face",
        "Pick another quantization, or use llama.cpp (`--engine llamacpp`).",
    ),
    _f(
        r"401|403|unauthorized|access to model .* restricted",
        "Hugging Face refused the download",
        "Ollama cannot use an HF token; use llama.cpp for gated models.",
    ),
    _f(
        r"model requires more system memory|insufficient memory|out of memory",
        "The model does not fit in this GPU's memory",
        "Pick a smaller quantization, a shorter --context, or a bigger GPU.",
    ),
    *COMMON_FAILURES,
)


class OllamaEngine:
    name = "ollama"
    label = "Ollama"
    image = "ollama/ollama:0.40.19"
    image_gib = 8.0
    image_pull_gb = 3.4  # compressed
    port = 11434
    min_compute_cap = 610
    min_cuda = 12.0
    health_path = "/"  # "Ollama is running"
    openai_base_path = "/v1"
    summary = "simplest GGUF runner; public repos and single-file quantizations only"
    api_key = False
    download_dir = MODEL_DIR

    def compatibility(self, details: ModelDetails) -> Compat:
        if details.fmt != "gguf":
            return Compat(False, "Ollama serves GGUF files; pick a GGUF repo or use vLLM.")
        if details.gated:
            return Compat(False, "Ollama cannot download gated repos; use llama.cpp.")
        if not details.gguf_variants:
            return Compat(False, "no usable GGUF files in this repo")
        return Compat(True)

    def min_compute_cap_for(self, details: ModelDetails) -> int:
        return self.min_compute_cap

    def served_name(self, repo_id: str, variant: str | None) -> str:
        return f"hf.co/{repo_id}:{variant}" if variant else f"hf.co/{repo_id}"

    def onstart(self, spec: DeploySpec) -> str:
        model = shlex.quote(spec.served_name)
        body = "\n".join(
            [
                "ollama serve &",
                "SERVE=$!",
                "for i in $(seq 60); do ollama list >/dev/null 2>&1 && break; sleep 1; done",
                f"if ollama pull {model}; then",
                # load it now (keep-alive -1 keeps it loaded), so the first message is fast
                f"  ollama run {model} 'Reply with OK.' >/dev/null 2>&1",
                "  echo 'summon: model loaded'",
                "  wait $SERVE",
                "else",
                "  kill $SERVE; false",
                "fi",
            ]
        )
        env = {
            "OLLAMA_HOST": f"127.0.0.1:{self.port}",
            "OLLAMA_MODELS": MODEL_DIR,
            "OLLAMA_KEEP_ALIVE": "-1",
            "OLLAMA_CONTEXT_LENGTH": str(spec.context),
            "OLLAMA_NUM_PARALLEL": "1",
        }
        return render_onstart(body, secrets={}, env=env, orphan_minutes=spec.orphan_minutes)

    def phase_from_log(self, line: str) -> Phase | None:
        for pattern, phase in _PHASES:
            if pattern.search(line):
                return phase
        return None

    def failure_from_log(self, text: str) -> Failure | None:
        return match_failure(text, _FAILURES)
