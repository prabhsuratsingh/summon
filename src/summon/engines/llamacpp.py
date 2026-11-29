"""llama.cpp (``llama-server``): the default for GGUF files.

Image facts (``ghcr.io/ggml-org/llama.cpp:server-cuda-b12826``, checked from its registry
config): CUDA 12.8 build, binary ``/app/llama-server``, 2.6 GB compressed. It downloads the
exact GGUF file from Hugging Face itself (``--hf-repo``/``--hf-file``, all shards of a split
file), honours ``HF_TOKEN`` for gated repos, and enforces ``--api-key`` on ``/v1``.
"""

import re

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

MODEL_DIR = "/workspace/models"

_PHASES: tuple[tuple[re.Pattern[str], Phase], ...] = (
    (re.compile(r"server is listening|all slots are idle|model loaded"), Phase.LOADING),
    (re.compile(r"llama_model_load|load_tensors|llama_context|offloaded \d+/\d+"), Phase.LOADING),
    (re.compile(r"download|Downloading|common_download|\.gguf.*%"), Phase.DOWNLOADING),
)

_FAILURES: tuple[Failure, ...] = (
    _f(
        r"failed to allocate|unable to allocate|cudaMalloc failed|out of memory",
        "The model and its context do not fit in this GPU's memory",
        "Pick a smaller quantization (e.g. Q4_K_M), a shorter --context, or a bigger GPU.",
    ),
    _f(
        r"unknown model architecture|failed to load model|error loading model",
        "llama.cpp could not load this GGUF file",
        "The architecture may be too new for this llama.cpp build; try another quantization "
        "or repo.",
    ),
    _f(
        r"failed to download|download failed|HTTP error 40[13]",
        "Downloading the GGUF file from Hugging Face failed",
        "Gated repo? Accept the licence and check `summon init --check`.",
    ),
    *COMMON_FAILURES,
)


class LlamaCppEngine:
    name = "llamacpp"
    label = "llama.cpp"
    image = "ghcr.io/ggml-org/llama.cpp:server-cuda-b12826"
    image_gib = 6.0
    image_pull_gb = 2.6  # compressed
    port = 8080
    min_compute_cap = 610  # Pascal or newer
    min_cuda = 12.8
    health_path = "/health"  # 503 while loading, 200 when ready
    openai_base_path = "/v1"
    summary = "the reference GGUF server; runs any quantization, small image, starts fast"
    api_key = True
    download_dir = MODEL_DIR

    def compatibility(self, details: ModelDetails) -> Compat:
        if details.fmt != "gguf":
            return Compat(False, "llama.cpp serves GGUF files; pick a GGUF repo or use vLLM.")
        if not details.gguf_variants:
            return Compat(False, "no usable GGUF files in this repo")
        return Compat(True)

    def min_compute_cap_for(self, details: ModelDetails) -> int:
        return self.min_compute_cap

    def served_name(self, repo_id: str, variant: str | None) -> str:
        return f"{repo_id}:{variant}" if variant else repo_id

    def onstart(self, spec: DeploySpec) -> str:
        if not spec.model_file:
            raise ValueError("llama.cpp needs the GGUF file to load (DeploySpec.model_file)")
        command = [
            "llama-server",
            "--hf-repo",
            spec.repo_id,
            "--hf-file",
            spec.model_file,
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--ctx-size",
            str(spec.context),
            "--parallel",
            "1",  # one conversation: the whole context is ours (slots split it otherwise)
            "--n-gpu-layers",
            "999",  # everything on the GPU(s); llama.cpp splits across GPUs by itself
            "--jinja",  # use the model's own chat template
            "--alias",
            spec.served_name,
            "--api-key",
            '"$SERVER_API_KEY"',
        ]
        secrets = {"SERVER_API_KEY": spec.api_key}
        if spec.hf_token:
            secrets["HF_TOKEN"] = spec.hf_token
        return render_onstart(
            command,
            secrets,
            env={"LLAMA_CACHE": MODEL_DIR},
            orphan_minutes=spec.orphan_minutes,
        )

    def phase_from_log(self, line: str) -> Phase | None:
        for pattern, phase in _PHASES:
            if pattern.search(line):
                return phase
        return None

    def failure_from_log(self, text: str) -> Failure | None:
        return match_failure(text, _FAILURES)
