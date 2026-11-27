"""Hugging Face token validation."""

from dataclasses import dataclass

import httpx2  # HTTP library used by huggingface_hub 2.x
from huggingface_hub import HfApi
from huggingface_hub.errors import HfHubHTTPError

from summon.core.errors import AuthError, ServiceError

TOKENS_URL = "https://huggingface.co/settings/tokens"


@dataclass(frozen=True)
class HfIdentity:
    username: str
    role: str | None  # "read", "write", "fineGrained", or None if not reported


def whoami(token: str, api: HfApi | None = None) -> HfIdentity:
    client = api or HfApi()
    try:
        info = client.whoami(token=token)
    except HfHubHTTPError as exc:
        status = exc.response.status_code if exc.response is not None else None
        if status in (401, 403):
            raise AuthError(
                "Hugging Face rejected the token",
                hint=f"Create a token with 'read' access at {TOKENS_URL}",
            ) from exc
        raise ServiceError("Hugging Face request failed", hint=str(exc)) from exc
    except httpx2.HTTPError as exc:  # huggingface_hub 2.x transport errors (not OSError)
        raise ServiceError(
            "Could not reach Hugging Face", hint=f"Check your internet connection. ({exc})"
        ) from exc
    access = info.get("auth", {}).get("accessToken", {})
    return HfIdentity(username=str(info.get("name", "?")), role=access.get("role"))
