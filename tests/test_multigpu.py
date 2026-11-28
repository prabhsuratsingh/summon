"""Splitting a model across several GPUs: which counts work, and the wizard's offer."""

import io
from pathlib import Path

import pytest
from conftest import ScriptedPrompter
from deploy_fakes import FakeVast, details, offer
from rich.console import Console

from summon.core import config
from summon.core.errors import SummonError
from summon.engines import registry
from summon.engines.base import DeploySpec
from summon.hub.inspect import parse_arch
from summon.providers.vast.models import Offer
from summon.providers.vast.query import OfferQuery
from summon.sizing import ArchConfig
from summon.ui import deploy_wizard
from summon.ui.deploy_wizard import DeployOptions

# Qwen2.5-32B: 40 attention heads, 8 key/value heads, 64 layers
QWEN_32B = ArchConfig(num_layers=64, num_kv_heads=8, head_dim=128, num_heads=40)
# Qwen2.5-0.5B: 14 attention heads, 2 key/value heads
QWEN_05B = ArchConfig(num_layers=24, num_kv_heads=2, head_dim=64, num_heads=14)


@pytest.fixture(autouse=True)
def ssh_key_configured() -> None:
    config.set_value("ssh.key_path", str(Path("/tmp/fake_key")))


def test_parse_arch_keeps_attention_heads() -> None:
    arch = parse_arch(
        {"num_hidden_layers": 64, "num_attention_heads": 40, "num_key_value_heads": 8,
         "hidden_size": 5120, "architectures": ["Qwen2ForCausalLM"]}
    )  # fmt: skip
    assert arch is not None and arch.num_heads == 40 and arch.num_kv_heads == 8


def test_tensor_parallel_needs_heads_to_divide() -> None:
    vllm, sglang = registry.get("vllm"), registry.get("sglang")
    big, small = details(arch=QWEN_32B), details(arch=QWEN_05B)
    assert registry.gpu_counts(vllm, big) == [2, 4, 8]
    assert registry.gpu_counts(sglang, small) == [2]
    assert "14 attention heads" in (registry.multi_gpu_problem(vllm, small, 4) or "")
    odd_kv = details(arch=ArchConfig(num_layers=2, num_kv_heads=3, head_dim=64, num_heads=24))
    assert "key/value heads" in (registry.multi_gpu_problem(vllm, odd_kv, 2) or "")
    one_kv = details(arch=ArchConfig(num_layers=2, num_kv_heads=1, head_dim=64, num_heads=8))
    assert registry.multi_gpu_problem(vllm, one_kv, 4) is None  # a single KV head is copied


def test_layer_splitting_engines_take_any_count() -> None:
    gguf = details(arch=QWEN_05B, fmt="gguf")
    for name in ("llamacpp", "ollama"):
        assert registry.gpu_counts(registry.get(name), gguf) == [2, 4, 8]


def test_engines_pass_the_gpu_count() -> None:
    spec = DeploySpec(
        repo_id="Qwen/Qwen2.5-32B-Instruct", served_name="q", context=8192, num_gpus=2,
        api_key="k",
    )  # fmt: skip
    assert "--tensor-parallel-size 2" in registry.get("vllm").onstart(spec)
    assert "--tp 2" in registry.get("sglang").onstart(spec)


class OnlyPairs(FakeVast):
    """Only 2-GPU machines for rent."""

    def search_offers(self, query: OfferQuery) -> list[Offer]:
        self.queries.append(query)
        if query.num_gpus != 2:
            return []
        return [offer(5, 500, dph=0.3, num_gpus=2, gpu_name="RTX 4090", gpu_ram=24576)]


def _run(vast: FakeVast, opts: DeployOptions, answers: list[object]) -> str:
    out = Console(file=io.StringIO(), width=120)
    deploy_wizard.run_deploy(
        out, ScriptedPrompter(answers), vast,  # type: ignore[arg-type]
        opts, inspect=lambda repo: details(repo, arch=QWEN_32B, weights_bytes=65 * 10**9),
        smoke=False,
    )  # fmt: skip
    assert isinstance(out.file, io.StringIO)
    return out.file.getvalue()


def test_wizard_offers_to_split_when_no_single_gpu_fits() -> None:
    vast = OnlyPairs()
    opts = DeployOptions(model="Qwen/Qwen2.5-32B-Instruct", engine="vllm", context=8192)
    output = _run(vast, opts, [2, 0, False])  # 2 GPUs, first offer, decline billing
    single, pair = vast.queries
    assert single.num_gpus == 1 and pair.num_gpus == 2
    assert pair.min_vram_gib < single.min_vram_gib * 0.6  # weights split in two
    assert "No GPU offers with" in output and "vLLM splits the model" in output
    assert vast.created == []  # declined at the cost confirmation


def test_yes_mode_suggests_gpus_instead_of_renting_several() -> None:
    opts = DeployOptions(model="Qwen/Qwen2.5-32B-Instruct", engine="vllm", yes=True)
    with pytest.raises(SummonError) as info:
        _run(OnlyPairs(), opts, [])
    assert "--gpus 2" in (info.value.hint or "")


def test_a_gpu_count_the_model_cannot_use_is_refused_early() -> None:
    vast = FakeVast()
    opts = DeployOptions(model="Qwen/Qwen2.5-0.5B-Instruct", engine="vllm", num_gpus=4, yes=True)
    out = Console(file=io.StringIO(), width=120)
    with pytest.raises(SummonError, match="cannot split") as info:
        deploy_wizard.run_deploy(
            out, ScriptedPrompter([]), vast,  # type: ignore[arg-type]
            opts, inspect=lambda repo: details(repo, arch=QWEN_05B), smoke=False,
        )  # fmt: skip
    assert info.value.hint == "Use --gpus 2."
    assert vast.queries == []  # nothing searched, nothing rented
