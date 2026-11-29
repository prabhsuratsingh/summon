"""Phase 7 engines: SGLang, llama.cpp, Ollama - scripts, compatibility, logs, GGUF deploys."""

import io
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest
from conftest import ScriptedPrompter
from deploy_fakes import FakeVast, details
from rich.console import Console
from test_engines import _working_bash

from summon.core import config, db
from summon.core.errors import SummonError
from summon.engines import registry
from summon.engines.base import EXIT_FILE, LOG_FILE, DeploySpec, Phase
from summon.engines.llamacpp import LlamaCppEngine
from summon.engines.ollama import OllamaEngine
from summon.engines.sglang import SglangEngine
from summon.hub.inspect import GgufVariant, ModelDetails
from summon.ui import deploy_wizard
from summon.ui.deploy_wizard import DeployOptions

Q4 = GgufVariant("Q4_K_M", ("Llama-3.2-3B-Instruct-Q4_K_M.gguf",), 2_000_000_000)
Q8_SPLIT = GgufVariant(
    "Q8_0", ("q8/model-00001-of-00002.gguf", "q8/model-00002-of-00002.gguf"), 3_400_000_000
)


def gguf(**kw: Any) -> ModelDetails:
    return details("bartowski/Llama-3.2-3B-Instruct-GGUF", fmt="gguf", quant="GGUF",
                   weights_bytes=None, gguf_variants=[Q4, Q8_SPLIT], **kw)  # fmt: skip


def spec(**kw: Any) -> DeploySpec:
    base: dict[str, Any] = {
        "repo_id": "bartowski/Llama-3.2-3B-Instruct-GGUF",
        "served_name": "bartowski/Llama-3.2-3B-Instruct-GGUF:Q4_K_M",
        "context": 8192,
        "num_gpus": 1,
        "api_key": "k3y",
        "model_file": Q4.files[0],
    }
    base.update(kw)
    return DeploySpec(**base)


# --------------------------------------------------------------------------- scripts


def test_sglang_onstart() -> None:
    script = SglangEngine().onstart(
        spec(
            repo_id="Qwen/Qwen2.5-7B-Instruct",
            served_name="Qwen/Qwen2.5-7B-Instruct",
            model_file=None,
            num_gpus=2,
        )
    )
    assert "python3 -m sglang.launch_server --model-path Qwen/Qwen2.5-7B-Instruct" in script
    assert "--host 127.0.0.1 --port 30000" in script and "--context-length 8192" in script
    assert "--tp 2" in script and '--api-key "$SERVER_API_KEY"' in script
    assert "/opt/sglang/bin" in script  # the image's venv is on PATH


def test_llamacpp_onstart() -> None:
    script = LlamaCppEngine().onstart(spec())
    assert "llama-server --hf-repo bartowski/Llama-3.2-3B-Instruct-GGUF" in script
    assert f"--hf-file {Q4.files[0]}" in script
    assert "--host 127.0.0.1 --port 8080 --ctx-size 8192 --parallel 1" in script
    assert "--alias bartowski/Llama-3.2-3B-Instruct-GGUF:Q4_K_M" in script
    assert '--api-key "$SERVER_API_KEY"' in script and "LLAMA_CACHE=/workspace/models" in script
    # llama-server finds its own libraries only via /app (live failure: libllama-server-impl.so)
    assert "LD_LIBRARY_PATH=/usr/local/nvidia/lib64:/usr/local/cuda/lib64:/app" in script
    with pytest.raises(ValueError):
        LlamaCppEngine().onstart(spec(model_file=None))


def test_ollama_onstart() -> None:
    engine = OllamaEngine()
    name = engine.served_name("bartowski/Llama-3.2-3B-Instruct-GGUF", "Q4_K_M")
    assert name == "hf.co/bartowski/Llama-3.2-3B-Instruct-GGUF:Q4_K_M"
    script = engine.onstart(spec(served_name=name))
    assert f"ollama pull {name}" in script
    assert "OLLAMA_HOST=127.0.0.1:11434" in script and "OLLAMA_CONTEXT_LENGTH=8192" in script
    assert "OLLAMA_KEEP_ALIVE=-1" in script and "OLLAMA_NUM_PARALLEL=1" in script
    assert "SERVER_API_KEY" not in script  # Ollama has no key; it is tunnel-only


@pytest.mark.parametrize(
    "script",
    [
        SglangEngine().onstart(spec(model_file=None, orphan_minutes=60)),
        LlamaCppEngine().onstart(spec(orphan_minutes=60)),
        OllamaEngine().onstart(spec(served_name="hf.co/a/b:Q4_K_M", orphan_minutes=60)),
    ],
)
def test_scripts_are_valid_bash(script: str) -> None:
    bash = _working_bash()
    if bash is None:
        pytest.skip("no working bash")
    result = subprocess.run([bash, "-n"], input=script, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert len(script) < 4000


def _bash_path(path: Path) -> str:
    if os.name == "nt":  # the 8.3 short form has no spaces (user names often do)
        import ctypes

        buf = ctypes.create_unicode_buffer(1024)
        if ctypes.windll.kernel32.GetShortPathNameW(str(path), buf, 1024):
            path = Path(buf.value)
    s = str(path).replace("\\", "/")
    return "/" + s[0].lower() + s[2:] if len(s) > 1 and s[1] == ":" else s


@pytest.mark.parametrize(("pull_ok", "exit_code"), [(True, "0"), (False, "1")])
def test_ollama_script_records_exit_status(tmp_path: Path, pull_ok: bool, exit_code: str) -> None:
    bash = _working_bash()
    if bash is None:
        pytest.skip("no working bash")
    bindir = tmp_path / "bin"
    bindir.mkdir()
    fake = bindir / "ollama"
    fake.write_text(
        "#!/bin/bash\n"
        'case "$1" in\n'
        "  serve) sleep 1; exit 0;;\n"
        "  list) exit 0;;\n"
        f"  pull) echo pulling manifest; exit {0 if pull_ok else 1};;\n"
        "  run) exit 0;;\n"
        "esac\n",
        newline="\n",
    )
    fake.chmod(0o755)
    work = tmp_path / "ws"
    work.mkdir()
    script = OllamaEngine().onstart(spec(served_name="hf.co/a/b:Q4_K_M"))
    script = script.replace("/workspace/summon", _bash_path(work))
    # run in the foreground: background jobs do not outlive the test's shell on Windows
    script = script.replace("nohup bash", "bash").replace("2>&1 &", "2>&1")
    (tmp_path / "onstart.sh").write_text(script, newline="\n")
    env = dict(os.environ, PATH=f"{_bash_path(bindir)}:/usr/bin:/bin")
    subprocess.run([bash, str(tmp_path / "onstart.sh")], env=env, timeout=60, check=False)
    assert (work / "exit_code").read_text().strip() == exit_code
    assert "pulling manifest" in (work / "engine.log").read_text()
    assert LOG_FILE.endswith("engine.log") and EXIT_FILE.endswith("exit_code")


# --------------------------------------------------------------------------- compatibility


def _usable(d: ModelDetails) -> list[str]:
    return [e.name for e, v in registry.compatible(d) if v.ok]


def test_engine_matrix() -> None:
    usable = _usable
    assert usable(details()) == ["vllm", "sglang"]
    assert usable(gguf()) == ["llamacpp", "ollama"]  # llama.cpp recommended for GGUF
    assert usable(gguf(gated="manual")) == ["llamacpp"]  # Ollama cannot use an HF token
    assert usable(details(quant="BNB")) == ["vllm"]


def test_ollama_refuses_split_files() -> None:
    ollama = registry.get("ollama")
    assert not registry.variant_compatibility(ollama, Q8_SPLIT).ok
    assert registry.variant_compatibility(ollama, Q4).ok
    assert registry.variant_compatibility(registry.get("llamacpp"), Q8_SPLIT).ok


def test_log_phases_and_failures() -> None:
    sg, lc, ol = SglangEngine(), LlamaCppEngine(), OllamaEngine()
    assert sg.phase_from_log("Load weight begin. avail mem=23.1 GB") is Phase.LOADING
    assert sg.phase_from_log("model.safetensors: 40%") is Phase.DOWNLOADING
    assert (
        lc.phase_from_log("common_download_file_single: downloading from https://")
        is Phase.DOWNLOADING
    )
    assert lc.phase_from_log("load_tensors: offloaded 29/29 layers to GPU") is Phase.LOADING
    assert ol.phase_from_log("pulling 6a0746a1ec1a:  45%") is Phase.DOWNLOADING
    assert ol.phase_from_log("success") is Phase.LOADING
    oom = sg.failure_from_log(
        "RuntimeError: Not enough memory. Please try to increase --mem-fraction-static"
    )
    assert oom is not None and "memory" in oom.message
    arch = lc.failure_from_log(
        "llama_model_load: error loading model: unknown model architecture: 'x'"
    )
    assert arch is not None and "could not load" in arch.message
    lib = lc.failure_from_log(
        "llama-server: error while loading shared libraries: libllama-server-impl.so: cannot open"
    )
    assert lib is not None and "library" in lib.message
    missing = ol.failure_from_log("Error: pull model manifest: file does not exist")
    assert missing is not None and "could not find" in missing.message


# --------------------------------------------------------------------------- wizard


@pytest.fixture(autouse=True)
def ssh_key() -> None:
    config.set_value("ssh.key_path", "/tmp/fake_key")


class Capture:
    specs: list[DeploySpec] = []  # noqa: RUF012 - test-only class state

    def __init__(self, client: FakeVast, engine: Any, **kw: Any) -> None:
        self.client, self.engine = client, engine

    def run(
        self, dep: db.Deployment, spec_: DeploySpec, offer: Any, disk_gib: float, spares: Any = ()
    ) -> Any:
        Capture.specs.append(spec_)
        raise KeyboardInterrupt  # stop before anything is rented


def run(opts: DeployOptions, answers: list[Any] | None = None) -> tuple[FakeVast, str]:
    Capture.specs = []
    vast = FakeVast()
    buf = io.StringIO()
    deploy_wizard.run_deploy(
        Console(file=buf, width=140, color_system=None),
        ScriptedPrompter(answers or []),
        vast,  # type: ignore[arg-type]
        opts,
        inspect=lambda r: gguf(),
        orchestrator_factory=Capture,  # type: ignore[arg-type]
        smoke=False,
    )
    return vast, buf.getvalue()


def test_gguf_yes_mode_uses_llamacpp_and_q4() -> None:
    vast, _out = run(DeployOptions(model="bartowski/Llama-3.2-3B-Instruct-GGUF", yes=True))
    (s,) = Capture.specs
    assert s.model_file == Q4.files[0]
    assert s.served_name == "bartowski/Llama-3.2-3B-Instruct-GGUF:Q4_K_M"
    q = vast.queries[0]
    assert q.min_cuda == 12.8 and q.min_compute_cap == 610
    assert q.disk_gib < 30  # small image + 2 GB file, not vLLM's 25 GB image
    dep = db.list_all()[0]
    assert dep.engine == "llamacpp" and dep.remote_port == 8080 and dep.model_file == Q4.files[0]


def test_gguf_with_ollama_and_variant_flag() -> None:
    run(DeployOptions(model="x/y", yes=True, engine="ollama", variant="Q4_K_M"))
    assert Capture.specs[0].served_name == "hf.co/bartowski/Llama-3.2-3B-Instruct-GGUF:Q4_K_M"
    assert db.list_all()[0].remote_port == 11434


def test_ollama_with_split_variant_is_refused() -> None:
    with pytest.raises(SummonError) as info:
        run(DeployOptions(model="x/y", yes=True, engine="ollama", variant="Q8_0"))
    assert "split into 2 files" in (info.value.hint or "")


def test_interactive_engine_choice_recommends_llamacpp() -> None:
    prompter_answers = ["Q4_K_M", "ollama", "4096", 0, False]  # variant, engine, ctx, GPU, no
    _, out = run(DeployOptions(model="x/y"), prompter_answers)
    assert "Engine: Ollama" in out and "no API key" in out


def test_variant_flag_on_safetensors_is_an_error() -> None:
    with pytest.raises(SummonError, match="only applies to GGUF"):
        deploy_wizard.select_variant(
            ScriptedPrompter([]), details(), DeployOptions(variant="Q4_K_M")
        )
