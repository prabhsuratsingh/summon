from typing import cast

import pytest
from hf_fakes import QWEN_CONFIG, FakeHfApi, config_transport, model_info
from huggingface_hub import HfApi

from summon.core.errors import SummonError
from summon.hub import inspect as hub_inspect
from summon.hub.inspect import Access, inspect_model
from summon.hub.search import search_models

GB = 1_000_000_000


# --------------------------------------------------------------------------- pure helpers


def test_group_gguf_merges_shards_and_skips_noise() -> None:
    files = [
        ("README.md", 100),
        ("m-Q4_K_M.gguf", 4 * GB),
        ("m-Q8_0/m-Q8_0-00002-of-00002.gguf", 3 * GB),
        ("m-Q8_0/m-Q8_0-00001-of-00002.gguf", 5 * GB),
        ("mmproj-m-F16.gguf", 1 * GB),
        ("m-Q4_0_4_4.gguf", 4 * GB),
    ]
    variants = hub_inspect.group_gguf(files)
    assert [v.label for v in variants] == ["Q4_K_M", "Q8_0"]
    q8 = variants[1]
    assert q8.is_sharded and q8.size_bytes == 8 * GB
    assert q8.files[0].endswith("00001-of-00002.gguf")


def test_safetensors_weight_bytes_skips_consolidated_and_subfolders() -> None:
    files = [
        ("consolidated.safetensors", 14 * GB),
        ("model-00001-of-00002.safetensors", 7 * GB),
        ("model-00002-of-00002.safetensors", 7 * GB),
        ("original/model.safetensors", 14 * GB),
        ("config.json", 1),
    ]
    assert hub_inspect.safetensors_weight_bytes(files) == 14 * GB
    assert hub_inspect.safetensors_weight_bytes([("consolidated.safetensors", 5)]) == 5
    assert hub_inspect.safetensors_weight_bytes([("config.json", 1)]) is None


def test_parse_arch_variants() -> None:
    arch = hub_inspect.parse_arch(QWEN_CONFIG)
    assert arch is not None
    assert (arch.num_layers, arch.num_kv_heads, arch.head_dim) == (28, 4, 128)
    assert arch.architecture == "Qwen2ForCausalLM"
    nested = hub_inspect.parse_arch(
        {"architectures": ["Gemma3ForConditionalGeneration"], "text_config": QWEN_CONFIG}
    )
    assert nested is not None and nested.num_layers == 28
    mha = hub_inspect.parse_arch(
        {"num_hidden_layers": 2, "num_attention_heads": 4, "hidden_size": 64}
    )
    assert mha is not None and (mha.num_kv_heads, mha.head_dim) == (4, 16)
    assert hub_inspect.parse_arch({"vocab_size": 10}) is None


def test_default_variant_prefers_q4_k_m() -> None:
    files = [("m-Q2_K.gguf", 2), ("m-Q4_K_M.gguf", 4), ("m-Q8_0.gguf", 8)]
    details = hub_inspect.ModelDetails(
        repo_id="x/y",
        fmt="gguf",
        quant="GGUF",
        params=1,
        gated=False,
        access=Access.OK,
        license=None,
        base_model=None,
        weights_bytes=None,
        gguf_variants=hub_inspect.group_gguf(files),
    )
    assert details.default_variant() is not None
    assert details.default_variant().label == "Q4_K_M"  # type: ignore[union-attr]
    assert details.variant("q8_0").label == "Q8_0"
    with pytest.raises(SummonError, match="No GGUF variant"):
        details.variant("Q5_K_M")


# --------------------------------------------------------------------------- inspect_model


def test_inspect_safetensors_model() -> None:
    repo = "Qwen/Qwen2.5-7B-Instruct"
    files = [
        ("model-00001-of-00002.safetensors", 8 * GB),
        ("model-00002-of-00002.safetensors", 7 * GB),
    ]
    api = FakeHfApi({repo: model_info(repo, files=files)})
    d = inspect_model(
        repo, api=cast(HfApi, api), hf_token="t", http=config_transport({repo: QWEN_CONFIG})
    )
    assert d.fmt == "safetensors" and d.quant == "BF16"
    assert d.weights_bytes == 15 * GB
    assert d.arch_source == "config.json" and d.max_context == 32768
    assert d.access is Access.OK
    assert d.engines == ["vllm", "sglang"]


def test_inspect_gguf_uses_base_model_config() -> None:
    repo, base = "bartowski/Qwen-GGUF", "Qwen/Qwen2.5-7B-Instruct"
    info = model_info(
        repo,
        files=[("Qwen-Q4_K_M.gguf", 4 * GB), ("Qwen-Q8_0.gguf", 8 * GB)],
        gguf={"total": 7_600_000_000, "context_length": 32768},
        tags=["gguf", "text-generation"],
        base_model=base,
    )
    api = FakeHfApi({repo: info})
    d = inspect_model(
        repo, api=cast(HfApi, api), hf_token=None, http=config_transport({base: QWEN_CONFIG})
    )
    assert d.fmt == "gguf" and d.weights_bytes is None
    assert [v.label for v in d.gguf_variants] == ["Q4_K_M", "Q8_0"]
    assert d.arch_source == f"base model {base}"
    assert d.params == 7_600_000_000 and d.max_context == 32768


def test_inspect_gated_without_access() -> None:
    repo = "meta-llama/Llama-3.1-8B-Instruct"
    api = FakeHfApi(
        {repo: model_info(repo, files=[("model.safetensors", 16 * GB)], gated="manual")},
        no_access={repo},
    )
    with_token = inspect_model(repo, api=cast(HfApi, api), hf_token="t", http=config_transport({}))
    assert with_token.access is Access.NEEDS_ACCEPTANCE
    assert with_token.arch is None  # config.json not fetched without access
    no_token = inspect_model(repo, api=cast(HfApi, api), hf_token="", http=config_transport({}))
    assert no_token.access is Access.NEEDS_TOKEN


def test_inspect_unsupported_and_missing() -> None:
    repo = "mlx-community/Qwen-4bit"
    api = FakeHfApi({repo: model_info(repo, files=[("model.safetensors", GB)], tags=["mlx"])})
    d = inspect_model(repo, api=cast(HfApi, api), hf_token=None, http=config_transport({}))
    assert d.fmt == "unsupported" and d.unsupported and "MLX" in d.unsupported
    with pytest.raises(SummonError, match="not found"):
        inspect_model("nope/nope", api=cast(HfApi, api), hf_token=None, http=config_transport({}))


# --------------------------------------------------------------------------- search


def test_search_filters_and_limits() -> None:
    listing = [
        model_info("Qwen/Qwen2.5-7B-Instruct", downloads=900),
        model_info("meta-llama/Llama-3.1-8B", tags=["text-generation"], downloads=800),  # base
        model_info("meta-llama/Llama-3.1-8B-Instruct", gated="manual", downloads=700),
        model_info("mlx-community/Qwen2.5-7B-Instruct-4bit", tags=["mlx"], downloads=600),
        model_info(
            "bartowski/Qwen2.5-7B-Instruct-GGUF",
            gguf={"total": 7_600_000_000},
            tags=["gguf", "conversational"],
            downloads=500,
        ),
    ]
    api = FakeHfApi(listing=listing)
    results = search_models("qwen", api=cast(HfApi, api))
    assert [r.repo_id for r in results] == [
        "Qwen/Qwen2.5-7B-Instruct",
        "meta-llama/Llama-3.1-8B",  # shown, marked (base)
        "meta-llama/Llama-3.1-8B-Instruct",
        "bartowski/Qwen2.5-7B-Instruct-GGUF",
    ]
    assert results[1].likely_base and not results[0].likely_base
    assert results[3].fmt == "gguf" and results[3].quant == "GGUF"
    assert results[0].approx_vram_gib is not None
    instruct = search_models("qwen", instruct_only=True, api=cast(HfApi, api))
    assert "meta-llama/Llama-3.1-8B" not in [r.repo_id for r in instruct]

    # no server-side pipeline filter: chat models carry several tags, or none
    assert "pipeline_tag" not in api.list_calls[0]
    assert api.list_calls[0]["sort"] == "downloads"

    no_gated = search_models("qwen", include_gated=False, limit=1, api=cast(HfApi, api))
    assert [r.repo_id for r in no_gated] == ["Qwen/Qwen2.5-7B-Instruct"]
    everything = search_models("qwen", instruct_only=False, api=cast(HfApi, api))
    assert "meta-llama/Llama-3.1-8B" in [r.repo_id for r in everything]


def test_search_keeps_image_capable_and_untagged_chat_models() -> None:
    """Live 2026-11-29: these were all hidden by a text-generation-only search."""
    listing = [
        model_info("Qwen/Qwen3.8-27B", pipeline_tag="image-text-to-text"),
        model_info("google/gemma-4-E4B-it", pipeline_tag="any-to-any"),
        model_info("mistralai/Mistral-7B-Instruct-v0.3", pipeline_tag=None),
        model_info("unsloth/Qwen3.8-27B-GGUF", gguf={"total": 27_000_000_000},
                   tags=["gguf"], pipeline_tag=None),
        model_info("deepseek-ai/DeepSeek-V3.2", tags=["text-generation"]),  # chat, no marker
        model_info("nvidia/Kimi-K2.6-NVFP4", no_safetensors_summary=True),
        # not chat models
        model_info("Qwen/Qwen3-Embedding-0.6B", pipeline_tag="feature-extraction"),
        model_info("Qwen/Qwen3-ASR-1.7B", pipeline_tag="automatic-speech-recognition"),
        model_info("someone/qwen3-embedding-gguf", tags=["gguf"], gguf={"total": 1},
                   pipeline_tag=None),
        model_info("deepseek-ai/DeepSeek-OCR", pipeline_tag="image-text-to-text"),
    ]  # fmt: skip
    results = search_models("x", api=cast(HfApi, FakeHfApi(listing=listing)))
    assert [r.repo_id for r in results] == [
        "Qwen/Qwen3.8-27B",
        "google/gemma-4-E4B-it",
        "mistralai/Mistral-7B-Instruct-v0.3",
        "unsloth/Qwen3.8-27B-GGUF",
        "deepseek-ai/DeepSeek-V3.2",
        "nvidia/Kimi-K2.6-NVFP4",
    ]
    kimi = results[-1]
    assert kimi.fmt == "safetensors" and kimi.params is None and kimi.quant == "FP4"
    assert kimi.unsupported is None  # inspecting the repo decides


def test_search_gguf_only_passes_filter() -> None:
    api = FakeHfApi(listing=[])
    search_models("x", gguf_only=True, api=cast(HfApi, api))
    assert api.list_calls[0]["filter"] == "gguf"
