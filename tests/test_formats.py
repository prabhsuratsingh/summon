import pytest

from summon.hub import formats


@pytest.mark.parametrize(
    ("filename", "label"),
    [
        ("Qwen2.5-7B-Instruct-Q4_K_M.gguf", "Q4_K_M"),
        ("model-q5_k_s.gguf", "Q5_K_S"),
        ("Qwen2.5-72B-Instruct-Q8_0/Qwen2.5-72B-Instruct-Q8_0-00001-of-00002.gguf", "Q8_0"),
        ("Llama-3.2-3B-Instruct-IQ3_XXS.gguf", "IQ3_XXS"),
        ("gemma-3-4b-it-UD-Q4_K_XL.gguf", "Q4_K_XL"),
        ("model-F16.gguf", "F16"),
        ("model-bf16.gguf", "BF16"),
        ("gpt-oss-20b-MXFP4.gguf", "MXFP4"),
        ("Qwen2.5-7B-Instruct-Q4_0_4_4.gguf", None),  # ARM-only repack, skipped
        ("README.md", None),
    ],
)
def test_gguf_label(filename: str, label: str | None) -> None:
    assert formats.gguf_label(filename) == label


@pytest.mark.parametrize(
    ("repo", "tags", "dtypes", "quant"),
    [
        ("Qwen/Qwen2.5-7B-Instruct-AWQ", [], ["I32", "F16"], "AWQ"),
        ("TheBloke/Llama-2-7B-GPTQ", [], [], "GPTQ"),
        ("RedHatAI/Llama-3.1-8B-Instruct-FP8", [], ["F8_E4M3", "BF16"], "FP8"),
        ("some/model", [], ["F8_E4M3"], "FP8"),
        ("nvidia/Qwen2.5-VL-7B-Instruct-NVFP4", [], ["F8_E4M3", "U8"], "FP4"),
        ("unsloth/llama-3-8b-bnb-4bit", [], [], "BNB"),
        ("Qwen/Qwen2.5-7B-Instruct", [], ["BF16"], "BF16"),
        ("x/y", [], [], None),
    ],
)
def test_detect_quant(repo: str, tags: list[str], dtypes: list[str], quant: str | None) -> None:
    assert formats.detect_quant(repo, tags, dtypes) == quant


def test_unsupported_formats() -> None:
    assert formats.unsupported_reason("mlx-community/Qwen2.5-7B-Instruct-4bit", ["mlx"])
    assert formats.unsupported_reason("turboderp/Llama-3-8B-exl2", [])
    assert formats.unsupported_reason("Qwen/Qwen2.5-7B-Instruct", ["safetensors"]) is None


def test_is_instruct() -> None:
    assert formats.is_instruct("Qwen/Qwen2.5-7B-Instruct", [])
    assert formats.is_instruct("google/gemma-2-9b-it", [])
    assert formats.is_instruct("org/base-model", ["conversational"])
    assert not formats.is_instruct("meta-llama/Llama-3.1-8B", ["text-generation"])


def test_suggested_engines() -> None:
    assert formats.suggested_engines("safetensors") == ["vllm", "sglang"]
    assert formats.suggested_engines("gguf") == ["ollama", "llamacpp"]
    assert formats.suggested_engines("unsupported") == []
