"""Recognising model formats and quantizations from repo names, tags and files."""

import re
from collections.abc import Iterable
from typing import Literal

Format = Literal["safetensors", "gguf", "unsupported"]

# Formats some repos ship that none of our engines load.
_UNSUPPORTED_MARKERS = {
    "mlx": "MLX (Apple Silicon only)",
    "exl2": "ExLlamaV2",
    "exl3": "ExLlamaV3",
    "onnx": "ONNX",
    "openvino": "OpenVINO",
    "coreml": "Core ML",
}

_GGUF_LABEL = re.compile(
    r"(?<![A-Za-z0-9])("
    r"IQ[1-4]_(?:XXS|XS|NL|S|M)"
    r"|Q[2-8]_K(?:_(?:XL|S|M|L))?"
    r"|Q[4-8]_[01]"
    r"|TQ[12]_0"
    r"|MXFP4"
    r"|BF16|F16|F32"
    # "_" excluded after the label so ARM-only repacks (Q4_0_4_4, Q4_0_8_8) are not
    # mistaken for Q4_0; they are useless on NVIDIA GPUs and are skipped.
    r")(?![A-Za-z0-9_])",
    re.IGNORECASE,
)
_INSTRUCT = re.compile(r"(instruct|chat|-it\b|-it-|assistant|-sft\b)", re.IGNORECASE)


def unsupported_reason(repo_id: str, tags: Iterable[str]) -> str | None:
    words = {t.lower() for t in tags} | set(re.split(r"[-_/.]", repo_id.lower()))
    for marker, name in _UNSUPPORTED_MARKERS.items():
        if marker in words:
            return f"{name} format is not served by vLLM, SGLang, Ollama or llama.cpp"
    return None


def detect_quant(repo_id: str, tags: Iterable[str], dtypes: Iterable[str] = ()) -> str | None:
    """Short label: AWQ, GPTQ, FP8, BNB, or the weight dtype (BF16, F16, F32)."""
    text = " ".join([repo_id.lower(), *(t.lower() for t in tags)])
    dtype_set = {d.upper() for d in dtypes}
    if "awq" in text:
        return "AWQ"
    if "gptq" in text:
        return "GPTQ"
    if "nvfp4" in text or "fp4" in text or "mxfp4" in text:
        return "FP4"  # 4-bit float; vLLM serves it on Blackwell GPUs (RTX 50xx, B200)
    if "fp8" in text or any(d.startswith("F8") for d in dtype_set):
        return "FP8"
    if "bnb" in text or "bitsandbytes" in text or "4bit" in text:
        return "BNB"
    for dtype in ("BF16", "F16", "F32"):
        if dtype in dtype_set:
            return dtype
    return None


def gguf_label(filename: str) -> str | None:
    """Quantization label of a GGUF file, e.g. ``Q4_K_M``; None if unrecognised."""
    matches = _GGUF_LABEL.findall(filename.rsplit("/", 1)[-1]) or _GGUF_LABEL.findall(filename)
    return matches[-1].upper() if matches else None


def is_instruct(repo_id: str, tags: Iterable[str]) -> bool:
    tag_set = {t.lower() for t in tags}
    return "conversational" in tag_set or bool(_INSTRUCT.search(repo_id))


def suggested_engines(fmt: Format) -> list[str]:
    """Engines that can load this format, best first (per-model checks: engines.registry)."""
    if fmt == "gguf":
        return ["llamacpp", "ollama"]
    if fmt == "safetensors":
        return ["vllm", "sglang"]
    return []
