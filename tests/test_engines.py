"""Engine adapters: generated onstart scripts, compatibility, log parsing."""

import shutil
import subprocess

import pytest
from deploy_fakes import details

from summon.core.errors import SummonError
from summon.engines import registry
from summon.engines.base import EXIT_FILE, LOG_FILE, DeploySpec, Phase, render_onstart
from summon.engines.vllm import VllmEngine

SPEC = DeploySpec(
    repo_id="Qwen/Qwen2.5-0.5B-Instruct",
    served_name="Qwen/Qwen2.5-0.5B-Instruct",
    context=8192,
    num_gpus=1,
    api_key="k3y-with_url-safe-chars",
)


def test_vllm_onstart_starts_server_on_localhost() -> None:
    script = VllmEngine().onstart(SPEC)
    assert "vllm serve Qwen/Qwen2.5-0.5B-Instruct --host 127.0.0.1 --port 8000" in script
    assert "--max-model-len 8192" in script
    assert "--gpu-memory-utilization 0.90" in script
    assert '--api-key "$SERVER_API_KEY"' in script
    assert "export SERVER_API_KEY=k3y-with_url-safe-chars" in script
    assert "--tensor-parallel-size" not in script
    assert "HF_TOKEN" not in script  # only sent for gated models
    assert f"> {LOG_FILE} 2>&1 &" in script
    assert f"echo $? > {EXIT_FILE}" in script
    assert len(script) < 4000


def test_vllm_onstart_multi_gpu_and_token() -> None:
    spec = DeploySpec(**{**SPEC.__dict__, "num_gpus": 2, "hf_token": "hf_abc"})
    script = VllmEngine().onstart(spec)
    assert "--tensor-parallel-size 2" in script
    assert "export HF_TOKEN=hf_abc" in script


def test_onstart_quotes_hostile_values() -> None:
    script = render_onstart(["serve", "a b;rm -rf /"], {"KEY": "x'y"}, env={})
    assert "'a b;rm -rf /'" in script
    assert "export KEY='x'\"'\"'y'" in script


def _working_bash() -> str | None:
    """A real bash (on Windows, `bash` may be the WSL stub with no distro installed)."""
    for candidate in (shutil.which("bash"), r"C:\Program Files\Gitinash.exe"):
        if not candidate:
            continue
        try:
            probe = subprocess.run(
                [candidate, "-c", "echo ok"], capture_output=True, text=True, timeout=10
            )
        except (OSError, subprocess.TimeoutExpired):
            continue
        if probe.stdout.strip() == "ok":
            return candidate
    return None


def test_onstart_is_valid_bash() -> None:
    bash = _working_bash()
    if bash is None:
        pytest.skip("no working bash")
    script = VllmEngine().onstart(SPEC)
    result = subprocess.run([bash, "-n"], input=script, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_vllm_compatibility() -> None:
    engine = VllmEngine()
    assert engine.compatibility(details()).ok
    gguf = engine.compatibility(details(fmt="gguf", quant="GGUF"))
    assert not gguf.ok and "Ollama" in gguf.reason
    fp4 = details(quant="FP4")
    assert engine.compatibility(fp4).warning
    assert registry.min_compute_cap(engine, fp4) == 1000
    assert registry.min_compute_cap(engine, details()) == 800


def test_vllm_phases_from_log() -> None:
    engine = VllmEngine()
    assert engine.phase_from_log("INFO Starting to load model Qwen/...") is Phase.DOWNLOADING
    assert engine.phase_from_log("model.safetensors:  45%|####") is Phase.DOWNLOADING
    assert engine.phase_from_log("Loading safetensors checkpoint shards: 100%") is Phase.LOADING
    assert engine.phase_from_log("Capturing CUDA graphs (decode)") is Phase.LOADING
    assert engine.phase_from_log("INFO: Application startup complete.") is Phase.LOADING
    assert engine.phase_from_log("some other line") is None


def test_vllm_failures_from_log() -> None:
    engine = VllmEngine()
    oom = engine.failure_from_log("torch.OutOfMemoryError: CUDA out of memory. Tried to")
    assert oom is not None and "memory" in oom.message and not oom.host_problem
    ctx = engine.failure_from_log(
        "ValueError: The model's max seq len (32768) is larger than the maximum number of "
        "tokens that can be stored in KV cache (20000)."
    )
    assert ctx is not None and "context" in ctx.message
    gated = engine.failure_from_log("huggingface_hub.errors.GatedRepoError: 401 Client Error")
    assert gated is not None and "Hugging Face" in gated.message
    driver = engine.failure_from_log("RuntimeError: CUDA driver version is insufficient")
    assert driver is not None and driver.host_problem
    assert engine.failure_from_log("all good") is None


def test_registry() -> None:
    assert registry.get("vllm").name == "vllm"
    assert registry.get("llama.cpp").name == "llamacpp"  # alias
    assert set(registry.ENGINES) == {"vllm", "sglang", "llamacpp", "ollama"}
    with pytest.raises(SummonError, match="Unknown"):
        registry.get("nope")
    safetensors = [e.name for e, v in registry.compatible(details()) if v.ok]
    assert safetensors == ["vllm", "sglang"]  # vLLM recommended
