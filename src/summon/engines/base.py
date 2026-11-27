"""The engine abstraction: everything engine-specific about serving a model on an instance.

An engine knows its Docker image, how to start itself (the instance's onstart script),
how to tell from its log how far loading has got, and which log lines mean it failed.
The deploy orchestrator does the rest and is the same for every engine.

Every engine runs the same way on the instance:

* the onstart script writes ``/workspace/summon/run.sh`` and starts it in the background;
* run.sh writes the engine's output to ``engine.log`` and, when the engine exits, its exit
  code to ``exit_code`` - so "the engine died" is a file test, not log guessing;
* the engine listens on ``127.0.0.1`` only, reachable just through the SSH tunnel.
"""

import re
import shlex
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from summon.hub.inspect import ModelDetails

REMOTE_DIR = "/workspace/summon"
LOG_FILE = f"{REMOTE_DIR}/engine.log"
EXIT_FILE = f"{REMOTE_DIR}/exit_code"
RUN_FILE = f"{REMOTE_DIR}/run.sh"

ONSTART_LIMIT = 4000  # Vast rejects longer onstart scripts


class Phase(StrEnum):
    """Deploy progress, in order. Stored in the local DB as the deployment's status."""

    CREATING = "creating"  # renting the offer
    PULLING_IMAGE = "pulling_image"  # host downloads and starts the engine image
    CONNECTING = "connecting"  # waiting for SSH
    DOWNLOADING = "downloading"  # engine downloads the weights from Hugging Face
    LOADING = "loading"  # weights into GPU memory, KV cache, warm-up
    READY = "ready"


PHASES: tuple[Phase, ...] = tuple(Phase)


@dataclass(frozen=True)
class Compat:
    ok: bool
    reason: str = ""  # why not, when not ok
    warning: str = ""  # ok, but worth telling the user


@dataclass(frozen=True)
class DeploySpec:
    """What to serve, independent of the engine."""

    repo_id: str
    served_name: str  # the "model" value clients send
    context: int  # max tokens per sequence (prompt + reply)
    num_gpus: int
    api_key: str  # required by the engine on every request
    hf_token: str | None = None  # only for gated models: the host can read it
    model_file: str | None = None  # GGUF engines: the file (first shard) to load


@dataclass(frozen=True)
class Failure:
    """A recognised fatal log pattern and what to tell the user."""

    pattern: re.Pattern[str]
    message: str
    hint: str
    host_problem: bool = False  # another machine might work


def _f(regex: str, message: str, hint: str, host_problem: bool = False) -> Failure:
    return Failure(re.compile(regex, re.IGNORECASE), message, hint, host_problem)


# Failures every engine can hit. Engines add their own in front.
COMMON_FAILURES: tuple[Failure, ...] = (
    _f(
        r"CUDA out of memory|OutOfMemoryError|out of memory",
        "The GPU ran out of memory",
        "Pick a shorter context, a quantized version (AWQ/GPTQ), or a GPU with more VRAM.",
    ),
    _f(
        r"No space left on device",
        "The instance ran out of disk",
        "Deploy again; summon will allocate more disk.",
        host_problem=True,
    ),
    _f(
        r"GatedRepoError|401 Client Error|403 Client Error|Access to model .* is restricted",
        "Hugging Face refused access to the model",
        "Accept the licence on the model page and check your token with `summon init --check`.",
    ),
    _f(
        r"RepositoryNotFoundError|404 Client Error",
        "The model was not found on Hugging Face",
        "Check the repo id.",
    ),
    _f(
        r"trust_remote_code|trust-remote-code",
        "This model needs custom Python code from its repo",
        "summon does not run remote code; pick a model with a standard architecture.",
    ),
    _f(
        r"no kernel image is available|CUDA driver version is insufficient"
        r"|CUDA error: (?:unknown error|initialization error)|cudaErrorNoDevice",
        "The GPU or its driver does not work with this engine build",
        "Pick another GPU.",
        host_problem=True,
    ),
    _f(
        r"(?:vllm|python3?|sglang|ollama|llama-server): (?:command )?not found",
        "The engine is missing from the image",
        "This is a bug in summon's engine setup; please report it.",
    ),
)


class Engine(Protocol):
    name: str  # "vllm"
    label: str  # "vLLM"
    image: str  # Docker image, pinned
    image_gib: float  # unpacked image size, for disk sizing
    port: int  # port the engine listens on inside the instance
    min_compute_cap: int  # Vast compute_cap x100
    min_cuda: float  # minimum host CUDA version (Vast cuda_max_good) for the image
    health_path: str
    openai_base_path: str

    def compatibility(self, details: ModelDetails) -> Compat: ...
    def onstart(self, spec: DeploySpec) -> str: ...
    def phase_from_log(self, line: str) -> Phase | None: ...
    def failure_from_log(self, text: str) -> Failure | None: ...


def render_onstart(command: Sequence[str], secrets: dict[str, str], env: dict[str, str]) -> str:
    """The onstart script for ``command`` (a literal argv; ``$VAR`` words stay unquoted).

    Secrets are written into run.sh (mode 700), not passed as Docker env: Vast does not
    reliably expose ``-e`` variables to onstart in SSH mode.
    """
    words = [w if w.startswith('"$') else shlex.quote(w) for w in command]
    exports = [f"export {k}={shlex.quote(v)}" for k, v in {**env, **secrets}.items()]
    run_sh = "\n".join(
        [
            "#!/bin/bash",
            # Vast's SSH mode starts onstart with a minimal environment.
            "export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:/usr/local/bin:$PATH",
            "export LD_LIBRARY_PATH=/usr/local/nvidia/lib64:/usr/local/cuda/lib64"
            ":${LD_LIBRARY_PATH:-}",
            *exports,
            f"cd {REMOTE_DIR}",
            " ".join(words),
            f"echo $? > {EXIT_FILE}",
        ]
    )
    script = "\n".join(
        [
            "#!/bin/bash",
            f"mkdir -p {REMOTE_DIR}",
            f"rm -f {EXIT_FILE}",
            "umask 077",
            f"cat > {RUN_FILE} <<'SUMMON_EOF'",
            run_sh,
            "SUMMON_EOF",
            f"chmod 700 {RUN_FILE}",
            f"nohup bash {RUN_FILE} > {LOG_FILE} 2>&1 &",
            "",
        ]
    )
    if len(script) > ONSTART_LIMIT:
        raise ValueError(f"onstart script is {len(script)} bytes; Vast allows {ONSTART_LIMIT}")
    return script


def match_failure(text: str, failures: Sequence[Failure]) -> Failure | None:
    for failure in failures:
        if failure.pattern.search(text):
            return failure
    return None
