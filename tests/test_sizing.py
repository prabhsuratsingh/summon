import pytest

from summon import sizing
from summon.sizing import GIB, ArchConfig

LLAMA_8B = ArchConfig(num_layers=32, num_kv_heads=8, head_dim=128, max_context=131072)
QWEN_7B = ArchConfig(num_layers=28, num_kv_heads=4, head_dim=128, max_context=32768)


def test_kv_bytes_per_token_matches_doc_example() -> None:
    # companion doc, section 3: 2 x 32 x 8 x 128 x 2 = 131,072 bytes
    assert LLAMA_8B.kv_bytes_per_token() == 131_072
    assert QWEN_7B.kv_bytes_per_token() == 57_344


def test_estimate_formula() -> None:
    weights = 15 * GIB
    e = sizing.estimate(weights, context=8192, arch=LLAMA_8B)
    assert e.weights_gib == pytest.approx(15.0)
    assert e.kv_gib == pytest.approx(1.0)  # 128 KiB x 8192 tokens
    assert e.vram_gib == pytest.approx((15 * 1.1 + 1.0 + 2.0) / 0.9)
    assert not e.kv_is_estimate
    assert e.min_gpu_gib == 24


def test_concurrency_scales_kv() -> None:
    one = sizing.estimate(GIB, context=4096, arch=LLAMA_8B, concurrency=1)
    four = sizing.estimate(GIB, context=4096, arch=LLAMA_8B, concurrency=4)
    assert four.kv_gib == pytest.approx(4 * one.kv_gib)


def test_fallback_kv_is_flagged_and_conservative() -> None:
    e = sizing.estimate(15 * GIB, context=8192, params=8_000_000_000)
    assert e.kv_is_estimate
    exact = sizing.estimate(15 * GIB, context=8192, arch=LLAMA_8B)
    assert e.kv_gib >= exact.kv_gib


def test_max_context_inverse_of_estimate() -> None:
    weights = 14 * GIB
    ctx = sizing.max_context(24, weights, arch=QWEN_7B)
    assert ctx == QWEN_7B.max_context  # 24 GB easily holds the full 32k
    tight = sizing.max_context(20, weights, arch=LLAMA_8B)
    assert 0 < tight < 131072 and tight % 1024 == 0
    assert sizing.estimate(weights, context=tight, arch=LLAMA_8B).vram_gib <= 20.0 + 1e-6


def test_max_context_zero_when_weights_do_not_fit() -> None:
    assert sizing.max_context(16, 15 * GIB, arch=LLAMA_8B) == 0


def test_min_gpu_tier() -> None:
    assert sizing.min_gpu_tier(7.9) == 8
    assert sizing.min_gpu_tier(24.0) == 24
    assert sizing.min_gpu_tier(24.1) == 32
    assert sizing.min_gpu_tier(500) is None


def test_default_context_and_disk() -> None:
    assert sizing.default_context(131072) == 16384
    assert sizing.default_context(4096) == 4096
    assert sizing.default_context(None) == 8192
    assert sizing.disk_gib(10 * GIB, image_gib=10) == pytest.approx(32.0)


def test_approx_weights_bytes() -> None:
    assert sizing.approx_weights_bytes(7_000_000_000, "BF16") == 14_000_000_000
    assert sizing.approx_weights_bytes(7_000_000_000, "awq") == 4_200_000_000
    assert sizing.approx_weights_bytes(None, "BF16") is None
