"""Minimal synchronous Vast.ai REST client.

Phase 1 covers account and SSH-key endpoints; offers and instances arrive in Phase 3.
Docs: https://docs.vast.ai/api-reference/introduction
"""

from types import TracebackType
from typing import Any, Self

import httpx

from summon.core.errors import AuthError, ServiceError
from summon.core.ssh import normalize
from summon.providers.vast.models import VastSshKey, VastUser

BASE_URL = "https://console.vast.ai/api/v0"
KEYS_URL = "https://cloud.vast.ai/manage-keys/"


class VastClient:
    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = BASE_URL,
        timeout: float = 20.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._http = httpx.Client(
            base_url=base_url,
            headers={"Authorization": f"Bearer {api_key}", "Accept": "application/json"},
            timeout=timeout,
            transport=transport,
        )

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._http.close()

    def _request(
        self, method: str, path: str, *, ok_404: bool = False, **kwargs: Any
    ) -> httpx.Response | None:
        try:
            response = self._http.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise ServiceError(
                "Could not reach Vast.ai", hint=f"Check your internet connection. ({exc})"
            ) from exc
        if response.status_code in (401, 403):
            raise AuthError(
                "Vast.ai rejected the API key",
                hint=f"Create or copy a key at {KEYS_URL}",
            )
        if response.is_redirect:
            # Vast redirects paths missing a trailing slash (301 + a JSON body). Never parse
            # a redirect as data: a POST that is redirected has not been applied.
            raise ServiceError(
                f"Vast.ai redirected {method} {path} to {response.headers.get('location')}",
                hint="This is a bug in summon's Vast client; please report it.",
            )
        if ok_404 and response.status_code == 404:
            return None
        if response.status_code == 429:
            raise ServiceError("Vast.ai rate limit hit", hint="Wait a few seconds and retry.")
        if response.is_error:
            raise ServiceError(
                f"Vast.ai returned HTTP {response.status_code} for {method} {path}",
                hint=_error_message(response),
            )
        return response

    def current_user(self) -> VastUser:
        response = self._request("GET", "/users/current/")
        assert response is not None
        return VastUser.model_validate(response.json())

    def list_ssh_keys(self) -> list[VastSshKey]:
        # The API answers 404 when the account has no keys yet.
        response = self._request("GET", "/ssh/", ok_404=True)
        if response is None:
            return []
        data = response.json()
        items = data if isinstance(data, list) else data.get("keys", [])
        return [VastSshKey.model_validate(item) for item in items]

    def add_ssh_key(self, public_key: str) -> VastSshKey:
        response = self._request("POST", "/ssh/", json={"ssh_key": public_key.strip()})
        assert response is not None
        data = response.json()
        return VastSshKey.model_validate(data.get("key", data))

    def ensure_ssh_key(self, public_key: str) -> tuple[VastSshKey | None, bool]:
        """Register ``public_key`` unless an identical key (ignoring comment) exists.

        Returns ``(key, created)``.
        """
        wanted = normalize(public_key)
        for existing in self.list_ssh_keys():
            if normalize(existing.text) == wanted:
                return existing, False
        return self.add_ssh_key(public_key), True


def _error_message(response: httpx.Response) -> str | None:
    try:
        body = response.json()
    except ValueError:
        return response.text[:200] or None
    if isinstance(body, dict):
        return str(body.get("msg") or body.get("error") or "") or None
    return None
