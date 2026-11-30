"""Shared Hugging Face client setup."""

from huggingface_hub import HfApi

from summon.core import secrets
from summon.core.secrets import Secret

HF_ENDPOINT = "https://huggingface.co"


def token() -> str | None:
    return secrets.get(Secret.HF_TOKEN)


def api(hf_token: str | None = None) -> HfApi:
    """An HfApi that uses the stored token (higher rate limits, gated access)."""
    return HfApi(endpoint=HF_ENDPOINT, token=hf_token or token())


def repo_exists(repo_id: str) -> bool:
    """Whether a model repo exists (gated ones count). Network errors count as no."""
    try:
        return api(token()).repo_exists(repo_id)
    except Exception:  # a suggestion only; never block the deploy on it
        return False


def repo_url(repo_id: str) -> str:
    return f"{HF_ENDPOINT}/{repo_id}"
