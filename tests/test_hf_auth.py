from typing import Any, cast

import httpx2
import pytest
from huggingface_hub import HfApi
from huggingface_hub.errors import HfHubHTTPError

from summon.core.errors import AuthError, ServiceError
from summon.hub.auth import whoami


class FakeApi:
    def __init__(self, result: dict[str, Any] | None = None, error: Exception | None = None):
        self.result = result
        self.error = error

    def whoami(self, token: str) -> dict[str, Any]:
        if self.error:
            raise self.error
        assert self.result is not None
        return self.result


def _http_error(status: int) -> HfHubHTTPError:
    request = httpx2.Request("GET", "https://huggingface.co/api/whoami-v2")
    return HfHubHTTPError("err", response=httpx2.Response(status, request=request))


def test_whoami_parses_identity() -> None:
    api = FakeApi({"name": "alice", "auth": {"accessToken": {"role": "read"}}})
    who = whoami("hf_x", api=cast(HfApi, api))
    assert (who.username, who.role) == ("alice", "read")


def test_whoami_401_is_auth_error() -> None:
    with pytest.raises(AuthError):
        whoami("bad", api=cast(HfApi, FakeApi(error=_http_error(401))))


def test_whoami_500_is_service_error() -> None:
    with pytest.raises(ServiceError):
        whoami("x", api=cast(HfApi, FakeApi(error=_http_error(500))))


def test_unreachable_endpoint_is_service_error() -> None:
    api = HfApi(endpoint="http://127.0.0.1:9")  # nothing listens on port 9
    with pytest.raises(ServiceError, match="Could not reach"):
        whoami("hf_x", api=api)
