"""SGLang: an alternative to vLLM for safetensors models, strong at multi-turn chat
(RadixAttention reuses the shared conversation prefix between turns).

Image facts (``lmsysorg/sglang:v0.5.23-runtime``, checked from its registry config):
CUDA 13.0, Python venv in ``/opt/sglang/bin``, entrypoint is NVIDIA's wrapper + bash, so
the server is started explicitly. 14.5 GB compressed - the biggest image summon uses.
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
    shell_command,
)
from summon.hub.inspect import ModelDetails

# Where a repo is pre-downloaded when SGLang would fetch duplicate weights (inside HF_HOME,
# so the download progress counts it).
LOCAL_MODELS = f"{HF_HOME}/local"

MEM_FRACTION_STATIC = 0.85  # weights + KV cache; the rest is activations/CUDA graphs

_PHASES: tuple[tuple[re.Pattern[str], Phase], ...] = (
    (re.compile(r"fired up and ready|Uvicorn running|Application startup complete"), Phase.LOADING),
    (
        re.compile(r"Load weight|Loading safetensors|Memory pool|KV Cache is allocated"),
        Phase.LOADING,
    ),
    (re.compile(r"Capture cuda graph|Capturing batches"), Phase.LOADING),
    (re.compile(r"Downloading|Fetching \d+ files|\.safetensors.*%"), Phase.DOWNLOADING),
)

_FAILURES: tuple[Failure, ...] = (
    _f(
        r"Not enough memory|increase --mem-fraction-static|max_total_num_tokens.*(?:too small|<)",
        "The model and its context do not fit in this GPU's memory",
        "Deploy again with a shorter --context or a bigger GPU.",
    ),
    _f(
        r"not supported|Unsupported architectures|is not supported",
        "SGLang does not support this model",
        "Try vLLM instead (`--engine vllm`).",
    ),
    *COMMON_FAILURES,
)


# Other weight formats SGLang does not load when safetensors exist: a download without an
# allow-list would fetch them too.
OTHER_WEIGHTS = ("*.bin", "*.pt", "*.pth", "*.ckpt", "*.h5", "*.msgpack", "*.onnx*", "*.gguf")


def predownload_command(repo_id: str, local_dir: str, ignore: tuple[str, ...]) -> str:
    script = (
        "import sys; from huggingface_hub import snapshot_download as d; "
        "d(sys.argv[1], local_dir=sys.argv[2], ignore_patterns=sys.argv[3:])"
    )
    return shell_command(["python3", "-c", script, repo_id, local_dir, *ignore, *OTHER_WEIGHTS])


class SglangEngine:
    name = "sglang"
    label = "SGLang"
    image = "lmsysorg/sglang:v0.5.23-runtime"
    image_gib = 35.0
    image_pull_gb = 14.5  # compressed
    port = 30000
    min_compute_cap = 800  # FlashInfer kernels: Ampere or newer
    min_cuda = 13.0
    health_path = "/health"
    openai_base_path = "/v1"
    summary = "fast multi-turn chat (reuses the conversation prefix); safetensors/AWQ/GPTQ/FP8"
    api_key = True
    download_dir = HF_HOME

    def compatibility(self, details: ModelDetails) -> Compat:
        if details.fmt == "gguf":
            return Compat(False, "GGUF files are served by llama.cpp or Ollama.")
        if details.fmt != "safetensors":
            return Compat(False, details.unsupported or "no safetensors weights")
        if details.quant == "BNB":
            return Compat(False, "bitsandbytes checkpoints are better served by vLLM.")
        if details.quant == "FP4":
            return Compat(True, warning="FP4 weights need a Blackwell GPU (RTX 50xx, B200).")
        return Compat(True)

    def min_compute_cap_for(self, details: ModelDetails) -> int:
        return 1000 if details.quant == "FP4" else self.min_compute_cap

    def served_name(self, repo_id: str, variant: str | None) -> str:
        return repo_id

    def onstart(self, spec: DeploySpec) -> str:
        model_path = f"{LOCAL_MODELS}/{spec.repo_id}" if spec.skip_patterns else spec.repo_id
        command = [
            "python3",
            "-m",
            "sglang.launch_server",
            "--model-path",
            model_path,
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--served-model-name",
            spec.served_name,
            "--context-length",
            str(spec.context),
            "--mem-fraction-static",
            f"{MEM_FRACTION_STATIC:.2f}",
        ]
        if spec.num_gpus > 1:
            command += ["--tp", str(spec.num_gpus)]
        command += ["--api-key", '"$SERVER_API_KEY"']
        secrets = {"SERVER_API_KEY": spec.api_key}
        if spec.hf_token:
            secrets["HF_TOKEN"] = spec.hf_token
        body: list[str] | str = command
        if spec.skip_patterns:
            # SGLang downloads every "*.safetensors" in the repo and only then drops the
            # duplicates (e.g. Mistral's consolidated.safetensors: twice the download).
            # Fetch just what it loads into a local folder and serve that instead.
            body = f"{predownload_command(spec.repo_id, model_path, spec.skip_patterns)} && " + (
                shell_command(command)
            )
        return render_onstart(
            body,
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
