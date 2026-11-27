import json

import httpx
import pytest
import respx

from summon.core.errors import AuthError, ServiceError
from summon.providers.vast.client import BASE_URL, VastClient


@respx.mock
def test_current_user_sends_bearer_and_parses() -> None:
    route = respx.get(f"{BASE_URL}/users/current/").mock(
        return_value=httpx.Response(200, json={"id": 7, "email": "a@b.c", "balance": 12.5})
    )
    with VastClient("KEY") as client:
        user = client.current_user()
    assert route.calls.last.request.headers["Authorization"] == "Bearer KEY"
    assert user.email == "a@b.c"
    assert user.available_credit == 12.5


@respx.mock
def test_credit_preferred_over_balance() -> None:
    respx.get(f"{BASE_URL}/users/current/").mock(
        return_value=httpx.Response(200, json={"id": 1, "balance": 0.0, "credit": 20.0})
    )
    with VastClient("KEY") as client:
        assert client.current_user().available_credit == 20.0


@respx.mock
def test_401_is_auth_error() -> None:
    respx.get(f"{BASE_URL}/users/current/").mock(
        return_value=httpx.Response(401, json={"success": False, "msg": "bad key"})
    )
    with VastClient("BAD") as client, pytest.raises(AuthError):
        client.current_user()


@respx.mock
def test_500_is_service_error_with_message() -> None:
    respx.get(f"{BASE_URL}/users/current/").mock(
        return_value=httpx.Response(500, json={"success": False, "msg": "boom"})
    )
    with VastClient("KEY") as client, pytest.raises(ServiceError) as info:
        client.current_user()
    assert info.value.hint == "boom"


@respx.mock
def test_network_error_is_service_error() -> None:
    respx.get(f"{BASE_URL}/users/current/").mock(side_effect=httpx.ConnectError("down"))
    with VastClient("KEY") as client, pytest.raises(ServiceError):
        client.current_user()


@respx.mock
def test_list_ssh_keys_404_means_none() -> None:
    respx.get(f"{BASE_URL}/ssh/").mock(return_value=httpx.Response(404, json={"msg": "none"}))
    with VastClient("KEY") as client:
        assert client.list_ssh_keys() == []


@respx.mock
def test_ensure_ssh_key_existing_ignores_comment() -> None:
    existing = [{"id": 3, "user_id": 1, "public_key": "ssh-ed25519 AAA old"}]
    respx.get(f"{BASE_URL}/ssh/").mock(return_value=httpx.Response(200, json=existing))
    post = respx.post(f"{BASE_URL}/ssh/")
    with VastClient("KEY") as client:
        key, created = client.ensure_ssh_key("ssh-ed25519 AAA new-comment")
    assert not created
    assert key is not None and key.id == 3
    assert not post.called


@respx.mock
def test_ensure_ssh_key_creates_when_missing() -> None:
    respx.get(f"{BASE_URL}/ssh/").mock(return_value=httpx.Response(200, json=[]))
    post = respx.post(f"{BASE_URL}/ssh/").mock(
        return_value=httpx.Response(
            200, json={"success": True, "key": {"id": 9, "public_key": "ssh-ed25519 BBB x"}}
        )
    )
    with VastClient("KEY") as client:
        key, created = client.ensure_ssh_key("ssh-ed25519 BBB x\n")
    assert created
    assert key is not None and key.text == "ssh-ed25519 BBB x"
    assert json.loads(post.calls.last.request.content) == {"ssh_key": "ssh-ed25519 BBB x"}


@respx.mock
def test_redirect_is_never_parsed_as_data() -> None:
    respx.get(f"{BASE_URL}/users/current/").mock(
        return_value=httpx.Response(
            301, json={"message": "moved"}, headers={"location": "https://elsewhere/"}
        )
    )
    with VastClient("KEY") as client, pytest.raises(ServiceError, match="redirected"):
        client.current_user()


def test_user_model_drops_api_key_and_names_user() -> None:
    from summon.providers.vast.models import VastUser

    user = VastUser.model_validate({"id": 1, "username": "u", "api_key": "SECRET", "credit": 3.0})
    assert "SECRET" not in repr(user) and "api_key" not in user.model_dump()
    assert user.display_name == "u"
