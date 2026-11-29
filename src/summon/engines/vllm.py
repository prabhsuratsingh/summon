"""vLLM: the default engine for safetensors models (BF16/FP16, AWQ, GPTQ, FP8).

Image facts (``vllm/vllm-openai:v0.34.0``, checked from its registry config): CUDA 13.0,
kernels for compute capability 7.5-12.0, entrypoint ``vllm serve``. Vast's SSH mode
replaces the entrypoint, so the onstart script starts the server itself.
"""

import re

from summon.engines.base import (
    COMMON_FAILURES,
    HF_ENV,
    HF_HOME,
    Compat,
    DeploySpec,
    Failure,
    Phase,
    _f,
    match_failure,
    render_onstart,
)
from summon.hub.inspect import ModelDetails

GPU_MEMORY_UTILIZATION = 0.90  # matches sizing.DEFAULT_MEM_FRACTION

_PHASES: tuple[tuple[re.Pattern[str], Phase], ...] = (
    (re.compile(r"Starting vLLM API server|Application startup complete"), Phase.LOADING),
    (re.compile(r"Loading safetensors|Loading weights took|Model loading took"), Phase.LOADING),
    (re.compile(r"KV cache|Capturing CUDA graph|torch\.compile|Memory profiling"), Phase.LOADING),
    (
        re.compile(r"Starting to load model|Downloading|\.safetensors.*%|Fetching \d+ files"),
        Phase.DOWNLOADING,
    ),
)

_FAILURES: tuple[Failure, ...] = (
    _f(
        r"larger than the maximum number of tokens that can be stored in KV cache"
        r"|No available memory for the cache blocks|max_model_len.*(?:exceeds|greater than)",
        "The context length does not fit in this GPU's memory",
        "Deploy again with a shorter --context or a bigger GPU.",
    ),
    _f(
        r"not supported|Model architectures \[.*\] (?:are|is) not supported",
        "vLLM does not support this model",
        "Pick another model, or try SGLang.",
    ),
    *COMMON_FAILURES,
)


class VllmEngine:
    name = "vllm"
    label = "vLLM"
    image = "vllm/vllm-openai:v0.34.0"
    image_gib = 25.0
    image_pull_gb = 10.0  # compressed
    port = 8000
    # The image has kernels for 7.5, but Turing lacks bf16 and FlashAttention; Ampere+
    # avoids a class of startup failures for a few cents more.
    min_compute_cap = 800
    min_cuda = 13.0
    health_path = "/health"
    openai_base_path = "/v1"
    summary = "the standard for safetensors/AWQ/GPTQ/FP8; fast, many users at once"
    api_key = True
    download_dir = HF_HOME

    def compatibility(self, details: ModelDetails) -> Compat:
        if details.fmt == "gguf":
            return Compat(
                False,
                "GGUF files are served by Ollama or llama.cpp. "
                "Pick the safetensors or AWQ version of this model for vLLM.",
            )
        if details.fmt != "safetensors":
            return Compat(False, details.unsupported or "no safetensors weights")
        if details.quant == "FP4":
            return Compat(True, warning="FP4 weights need a Blackwell GPU (RTX 50xx, B200).")
        if details.quant == "BNB":
            return Compat(True, warning="bitsandbytes models load slowly in vLLM; AWQ is faster.")
        return Compat(True)

    def min_compute_cap_for(self, details: ModelDetails) -> int:
        return 1000 if details.quant == "FP4" else self.min_compute_cap

    def served_name(self, repo_id: str, variant: str | None) -> str:
        return repo_id

    def onstart(self, spec: DeploySpec) -> str:
        command = [
            "vllm",
            "serve",
            spec.repo_id,
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--served-model-name",
            spec.served_name,
            "--max-model-len",
            str(spec.context),
            "--gpu-memory-utilization",
            f"{GPU_MEMORY_UTILIZATION:.2f}",
        ]
        if spec.num_gpus > 1:
            command += ["--tensor-parallel-size", str(spec.num_gpus)]
        command += ["--api-key", '"$SERVER_API_KEY"']
        secrets = {"SERVER_API_KEY": spec.api_key}
        if spec.hf_token:
            secrets["HF_TOKEN"] = spec.hf_token
        return render_onstart(
            command,
            secrets,
            env=HF_ENV,
            orphan_minutes=spec.orphan_minutes,
        )

    def phase_from_log(self, line: str) -> Phase | None:
        for pattern, phase in _PHASES:
            if pattern.search(line):
                return phase
        return None

    def failure_from_log(self, text: str) -> Failure | None:
        return match_failure(text, _FAILURES)
