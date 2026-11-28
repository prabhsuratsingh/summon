"""Synchronous Vast.ai REST client.

Docs: https://docs.vast.ai/api-reference/introduction. Where the docs and the live
API disagree, this follows the live API (verified by hand):

* every path needs a trailing slash, or Vast answers 301 with a JSON body;
* listing instances is ``GET /api/v1/instances/`` (v0 answers 410 Gone);
* SSH keys come back under ``public_key``; GPU names in filters use spaces.
"""

import math
import re
import time
from collections.abc import Callable
from types import TracebackType
from typing import Any, Literal, Self

import httpx

from summon.core.errors import AuthError, ServiceError
from summon.core.ssh import normalize
from summon.providers.vast.models import Instance, Offer, VastSshKey, VastUser
from summon.providers.vast.query import OfferQuery

ROOT_URL = "https://console.vast.ai"
BASE_URL = f"{ROOT_URL}/api/v0"
KEYS_URL = "https://cloud.vast.ai/manage-keys/"
DEFAULT_IMAGE = "vastai/base-image:@vastai-automatic-tag"
LABEL_PREFIX = "summon:"

RunType = Literal["ssh", "ssh_direct", "ssh_proxy", "args"]

_ENV_KEY = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_ENV_VALUE = re.compile(r"^[^\s\"'\\]*$")


class OfferUnavailableError(ServiceError):
    """The offer was rented by someone else (or withdrawn) before we could take it."""


class InstanceFailedError(ServiceError):
    """The host could not start the instance (image pull/build failure, etc.)."""


class VastClient:
    def __init__(
        self,
        api_key: str,
        *,
        root_url: str = ROOT_URL,
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._transport = transport
        self._http = httpx.Client(
            base_url=root_url,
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

    # ----------------------------------------------------------------------- transport

    def _request(
        self, method: str, path: str, *, ok_404: bool = False, **kwargs: Any
    ) -> httpx.Response | None:
        try:
            response = self._http.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise ServiceError(
                "Could not reach Vast.ai", hint=f"Check your internet connection. ({exc})"
            ) from exc
        message = _error_message(response)
        if response.status_code == 401 or (
            response.status_code == 403 and "key" in (message or "").lower()
        ):
            raise AuthError("Vast.ai rejected the API key", hint=f"Check your key at {KEYS_URL}")
        if response.is_redirect:
            # Never parse a redirect as data: a redirected POST/PUT has not been applied.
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
                hint=message,
            )
        return response

    def _json(self, method: str, path: str, **kwargs: Any) -> Any:
        response = self._request(method, path, **kwargs)
        assert response is not None
        return response.json()

    # ----------------------------------------------------------------------- account

    def current_user(self) -> VastUser:
        return VastUser.model_validate(self._json("GET", "/api/v0/users/current/"))

    def list_ssh_keys(self) -> list[VastSshKey]:
        # The API answers 404 when the account has no keys yet.
        response = self._request("GET", "/api/v0/ssh/", ok_404=True)
        if response is None:
            return []
        data = response.json()
        items = data if isinstance(data, list) else data.get("keys", [])
        return [VastSshKey.model_validate(item) for item in items]

    def add_ssh_key(self, public_key: str) -> VastSshKey:
        data = self._json("POST", "/api/v0/ssh/", json={"ssh_key": public_key.strip()})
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

    # ----------------------------------------------------------------------- offers

    def search_offers(self, query: OfferQuery) -> list[Offer]:
        data = self._json("POST", "/api/v0/bundles/", json=query.to_body())
        offers = data.get("offers", []) if isinstance(data, dict) else []
        return [Offer.model_validate(o) for o in offers]

    def get_offer(
        self, offer_id: int, disk_gib: float, interruptible: bool = False
    ) -> Offer | None:
        """Re-fetch one offer (priced for ``disk_gib``), or None if it is no longer rentable."""
        body = {
            "id": {"eq": offer_id},
            "rentable": {"eq": True},
            "rented": {"eq": False},
            "allocated_storage": math.ceil(disk_gib),
            "type": "bid" if interruptible else "ondemand",
            "limit": 1,
        }
        data = self._json("POST", "/api/v0/bundles/", json=body)
        offers = data.get("offers", []) if isinstance(data, dict) else []
        return Offer.model_validate(offers[0]) if offers else None

    # ----------------------------------------------------------------------- instances

    def create_instance(
        self,
        offer_id: int,
        *,
        image: str = DEFAULT_IMAGE,
        disk_gib: float,
        label: str,
        env: dict[str, str] | None = None,
        ports: list[int] | None = None,
        onstart: str | None = None,
        runtype: RunType = "ssh_direct",
        bid_price: float | None = None,
    ) -> int:
        """Rent ``offer_id``. Returns the new instance id. Billing starts now."""
        body: dict[str, Any] = {
            "image": image,
            "disk": round(disk_gib, 1),
            "label": label,
            "runtype": runtype,
            "env": docker_env(env or {}, ports or []),
            "cancel_unavail": True,  # fail fast if the offer is gone instead of queueing
        }
        if onstart:
            if len(onstart) > 4000:
                raise ValueError("onstart script exceeds Vast's ~4 KB limit")
            body["onstart"] = onstart
        if bid_price is not None:
            body["price"] = bid_price
        try:
            data = self._json("PUT", f"/api/v0/asks/{offer_id}/", json=body)
        except ServiceError as exc:
            if (
                " 404 " in exc.message
                or " 410 " in exc.message
                or "no_such_ask" in (exc.hint or "")
            ):
                raise OfferUnavailableError(
                    f"Offer {offer_id} is no longer available", hint="Pick another offer."
                ) from exc
            raise
        if not data.get("success") or "new_contract" not in data:
            raise ServiceError("Vast.ai did not create the instance", hint=str(data)[:200])
        return int(data["new_contract"])

    def get_instance(self, instance_id: int) -> Instance | None:
        """One instance, or None if it no longer exists."""
        response = self._request("GET", f"/api/v0/instances/{instance_id}/", ok_404=True)
        if response is None:
            return None
        data = response.json().get("instances")
        if not data:  # destroyed instances come back as null/empty
            return None
        return Instance.model_validate(data)

    def list_instances(self, label_prefix: str | None = None) -> list[Instance]:
        """All instances on the account (paginated v1 endpoint), optionally by label prefix."""
        out: list[Instance] = []
        params: dict[str, Any] = {"limit": 25}
        while True:
            data = self._json("GET", "/api/v1/instances/", params=params)
            out.extend(Instance.model_validate(i) for i in data.get("instances") or [])
            token = data.get("next_token")
            if not token:
                break
            params["after_token"] = token
        if label_prefix:
            out = [i for i in out if (i.label or "").startswith(label_prefix)]
        return out

    def destroy_instance(self, instance_id: int) -> bool:
        """Destroy (stop billing, delete data). False if it was already gone."""
        response = self._request("DELETE", f"/api/v0/instances/{instance_id}/", ok_404=True)
        return response is not None

    def set_state(self, instance_id: int, state: Literal["running", "stopped"]) -> None:
        """Stop or start. A stopped instance still bills for its disk."""
        self._json("PUT", f"/api/v0/instances/{instance_id}/", json={"state": state})

    def logs(self, instance_id: int, tail: int = 200, wait_s: float = 15.0) -> str:
        """Container logs. Vast uploads them to a temporary URL that we then download."""
        data = self._json(
            "PUT", f"/api/v0/instances/request_logs/{instance_id}/", json={"tail": str(tail)}
        )
        url = data.get("result_url")
        if not url:
            raise ServiceError("Vast.ai returned no log URL", hint=str(data.get("msg") or ""))
        deadline = time.monotonic() + wait_s
        # Presigned S3 URL: must be fetched WITHOUT our Authorization header.
        with httpx.Client(timeout=20.0, transport=self._transport) as plain:
            while True:
                r = plain.get(url)
                if r.status_code == 200:
                    return r.text
                if time.monotonic() > deadline:
                    raise ServiceError("Logs were not ready in time", hint="Try again shortly.")
                time.sleep(1.0)

    def wait_until(
        self,
        instance_id: int,
        predicate: Callable[[Instance], bool],
        *,
        timeout_s: float,
        poll_s: float = 5.0,
        on_update: Callable[[Instance], None] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> Instance:
        """Poll until ``predicate(instance)`` is true.

        Raises InstanceFailedError as soon as the host reports an error (Vast leaves such
        instances in "loading" forever, still billing), ServiceError on timeout or if the
        instance disappears.
        """
        deadline = time.monotonic() + timeout_s
        misses = 0
        while True:
            try:
                inst = self.get_instance(instance_id)
            except ServiceError:
                # A rate limit or network blip is not a failed instance: skip this poll.
                misses += 1
                if misses >= 6 or time.monotonic() > deadline:
                    raise
                sleep(poll_s)
                continue
            misses = 0
            if inst is None:
                raise ServiceError(f"Instance {instance_id} disappeared")
            if on_update:
                on_update(inst)
            if predicate(inst):
                return inst
            if inst.failure:
                raise InstanceFailedError(
                    f"Instance {instance_id} failed on the host: {inst.failure}",
                    hint="This is a problem with that machine. Destroy it and pick another offer.",
                )
            if time.monotonic() > deadline:
                raise ServiceError(
                    f"Instance {instance_id} not ready after {int(timeout_s)} s",
                    hint=f"Last status: {inst.status}",
                )
            sleep(poll_s)


def docker_env(env: dict[str, str], ports: list[int]) -> str:
    """Vast's ``env`` field is a docker-style flag string: ``-e K=V -p 8000:8000``.

    Values are restricted to characters that need no quoting, so nothing is mis-parsed.
    """
    parts: list[str] = []
    for key, value in env.items():
        if not _ENV_KEY.match(key):
            raise ValueError(f"Invalid environment variable name: {key!r}")
        if not _ENV_VALUE.match(value):
            raise ValueError(f"Environment value for {key} contains spaces or quotes")
        parts.append(f"-e {key}={value}")
    parts.extend(f"-p {p}:{p}" for p in ports)
    return " ".join(parts)


def _error_message(response: httpx.Response) -> str | None:
    if not response.is_error:
        return None
    try:
        body = response.json()
    except ValueError:
        return response.text[:200] or None
    if isinstance(body, dict):
        return str(body.get("msg") or body.get("error") or body.get("detail") or "") or None
    return None
