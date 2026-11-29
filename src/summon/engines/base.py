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
HEARTBEAT_FILE = f"{REMOTE_DIR}/heartbeat"
WATCHDOG_FILE = f"{REMOTE_DIR}/watchdog.sh"
WATCHDOG_STATUS = f"{REMOTE_DIR}/watchdog.status"
WATCHDOG_LOG = f"{REMOTE_DIR}/watchdog.log"
HEARTBEAT_COMMAND = f"touch {HEARTBEAT_FILE}"
HF_HOME = "/workspace/huggingface"  # Hugging Face cache for vLLM and SGLang
# Environment for engines that download through huggingface_hub (vLLM, SGLang).
# HF_XET_HIGH_PERFORMANCE: measured live on one 4.85 Gbps host, 3.1 GB file, alternating
# runs: 249/283 MB/s by default vs 329/351 MB/s with it (+25%), peak RAM 1.1-1.8 -> 2.2 GB.
HF_ENV = {
    "HF_HOME": HF_HOME,
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "HF_XET_HIGH_PERFORMANCE": "1",
}

ONSTART_LIMIT = 4000  # Vast rejects longer onstart scripts

# After a resume: start run.sh (and the watchdog) unless they already run - whether Vast
# re-ran onstart is not something to rely on. Processes are found through /proc, since
# minimal images lack pgrep. The patterns never match this command's own text: the "[r]"
# regex does not match its literal self, and paths go through $D unexpanded.
ENGINE_RESTART_COMMAND = (
    f"D={REMOTE_DIR}; sleep 5; cd $D || exit 1; "
    'running() { grep -lsa "summon/[$1]$2" /proc/[0-9]*/cmdline >/dev/null; }; '
    'if ! running r un.sh; then rm -f "$D/exit_code"; '
    'setsid nohup bash "$D/run.sh" > "$D/engine.log" 2>&1 < /dev/null & fi; '
    'if [ -f "$D/watchdog.sh" ] && ! running w atchdog.sh; then '
    'setsid nohup bash "$D/watchdog.sh" > /dev/null 2>&1 < /dev/null & fi; '
    "echo restarted"
)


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
    orphan_minutes: int = 0  # instance destroys itself after this long without contact
    download_bytes: int | None = None  # expected weight bytes, for download progress
    skip_patterns: tuple[str, ...] = ()  # duplicate weight files not to download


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
        # Seen live (vLLM on an RTX 5090 host): 5 retries over ~9 minutes, then
        # "We couldn't connect to 'https://huggingface.co'" - while it answered from here.
        r"couldn't connect to 'https://huggingface\.co'|Max retries exceeded with url"
        r"|Failed to establish a new connection|Temporary failure in name resolution"
        r"|Could not resolve host|lookup huggingface\.co.*no such host"
        r"|dial tcp .*(?:i/o timeout|connection refused)",
        "The instance could not reach Hugging Face to download the model",
        "Most likely that machine's network; another machine usually works. "
        "If it keeps happening, check https://status.huggingface.co",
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
        r"error while loading shared libraries",
        "The engine could not start: a library it needs was not found",
        "This is a bug in summon's engine setup; please report it with the log below.",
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
    image_pull_gb: float  # compressed: what the host downloads, for time-to-ready
    port: int  # port the engine listens on inside the instance
    min_compute_cap: int  # Vast compute_cap x100
    min_cuda: float  # minimum host CUDA version (Vast cuda_max_good) for the image
    health_path: str
    openai_base_path: str
    summary: str  # one line for the engine picker
    api_key: bool  # does the engine enforce our API key (all are tunnel-only either way)
    download_dir: str  # where the engine stores downloaded weights on the instance

    def compatibility(self, details: ModelDetails) -> Compat: ...
    def min_compute_cap_for(self, details: ModelDetails) -> int: ...
    def served_name(self, repo_id: str, variant: str | None) -> str: ...
    def onstart(self, spec: DeploySpec) -> str: ...
    def phase_from_log(self, line: str) -> Phase | None: ...
    def failure_from_log(self, text: str) -> Failure | None: ...


def watchdog_script(orphan_minutes: int) -> str:
    """Safety net if the laptop disappears: destroy the instance after ``orphan_minutes``
    without a heartbeat (summon touches the heartbeat file over SSH while it is connected).

    Uses Vast's per-instance key (``CONTAINER_API_KEY``/``CONTAINER_ID``, set by Vast in
    every container) - never the user's account key. If the key is missing the watchdog
    reports "no-key" and the CLI warns at deploy time.
    """
    url = "https://console.vast.ai/api/v0/instances/"
    return "\n".join(
        [
            "#!/bin/bash",
            # onstart may not see Vast's container variables; PID 1 always has them
            'if [ -z "$CONTAINER_API_KEY" ]; then',
            r"  export $(tr '\0' '\n' < /proc/1/environ | grep -E '^CONTAINER_(API_KEY|ID)=')",
            "fi",
            f"touch {HEARTBEAT_FILE}",
            'if [ -z "$CONTAINER_API_KEY" ] || [ -z "$CONTAINER_ID" ]; then',
            f"  echo no-key > {WATCHDOG_STATUS}; exit 0",
            "fi",
            f"echo armed {orphan_minutes} > {WATCHDOG_STATUS}",
            "while sleep 60; do",
            f"  age=$(( $(date +%s) - $(stat -c %Y {HEARTBEAT_FILE}) ))",
            f"  if [ $age -gt {orphan_minutes * 60} ]; then",
            f'    echo "$(date -u) no contact for ${{age}}s: destroying" >> {WATCHDOG_LOG}',
            "    python3 -c 'import os,urllib.request as u;"
            f'r=u.Request("{url}"+os.environ["CONTAINER_ID"]+"/",method="DELETE",'
            'headers={"Authorization":"Bearer "+os.environ["CONTAINER_API_KEY"]});'
            f"print(u.urlopen(r,timeout=30).status)' >> {WATCHDOG_LOG} 2>&1",
            "    sleep 300",
            "  fi",
            "done",
        ]
    )


def shell_command(argv: Sequence[str]) -> str:
    """Quote ``argv`` for bash; words starting with ``"$`` (env references) stay as they are."""
    return " ".join(w if w.startswith('"$') else shlex.quote(w) for w in argv)


def render_onstart(
    command: Sequence[str] | str,
    secrets: dict[str, str],
    env: dict[str, str],
    orphan_minutes: int = 0,
) -> str:
    """The onstart script for ``command``: an argv (see :func:`shell_command`) or a bash
    snippet whose last command's exit status is the engine's.

    Secrets are written into run.sh (mode 700), not passed as Docker env: Vast does not
    reliably expose ``-e`` variables to onstart in SSH mode.
    """
    body = command if isinstance(command, str) else shell_command(command)
    exports = [f"export {k}={shlex.quote(v)}" for k, v in {**env, **secrets}.items()]
    run_sh = "\n".join(
        [
            "#!/bin/bash",
            # Vast's SSH mode starts onstart with a minimal environment.
            # (+ where SGLang's venv and llama.cpp's binaries live in their images)
            "export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:/usr/local/bin"
            ":/opt/sglang/bin:/app:$PATH",
            # /app: llama-server's RUNPATH is "/app/build/bin:" - its trailing empty entry
            # means "current directory", which only works from the image's WORKDIR (/app).
            # We cd elsewhere, so name its libraries' directory explicitly.
            "export LD_LIBRARY_PATH=/usr/local/nvidia/lib64:/usr/local/cuda/lib64:/app"
            ":${LD_LIBRARY_PATH:-}",
            *exports,
            f"cd {REMOTE_DIR}",
            body,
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
        ]
    )
    if orphan_minutes > 0:
        script += "\n" + "\n".join(
            [
                f"cat > {WATCHDOG_FILE} <<'SUMMON_EOF'",
                watchdog_script(orphan_minutes),
                "SUMMON_EOF",
                f"nohup bash {WATCHDOG_FILE} > /dev/null 2>&1 &",
            ]
        )
    script += "\n"
    if len(script) > ONSTART_LIMIT:
        raise ValueError(f"onstart script is {len(script)} bytes; Vast allows {ONSTART_LIMIT}")
    return script


def match_failure(text: str, failures: Sequence[Failure]) -> Failure | None:
    for failure in failures:
        if failure.pattern.search(text):
            return failure
    return None
