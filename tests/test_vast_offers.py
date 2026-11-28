"""Offer search, instance lifecycle and logs against a mocked Vast API."""

import json
import time

import httpx
import pytest
import respx

from summon import sizing
from summon.core.errors import ServiceError
from summon.providers.vast.client import (
    BASE_URL,
    ROOT_URL,
    OfferUnavailableError,
    VastClient,
    docker_env,
)
from summon.providers.vast.models import Instance, Offer
from summon.providers.vast.query import OfferQuery

OFFER = {
    "id": 123,
    "gpu_name": "RTX 3090 Ti",
    "num_gpus": 1,
    "gpu_ram": 24564,
    "dph_total": 0.19,
    "min_bid": 0.12,
    "inet_down": 937.5,
    "geolocation": "United Kingdom, GB",
    "reliability2": 0.992,
    "cuda_max_good": 12.4,
    "compute_cap": 860,
    "api_key_like_unknown_field": "ignored",
}


def instance_json(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "id": 777,
        "label": "summon:test",
        "actual_status": "running",
        "ssh_host": "ssh5.vast.ai",
        "ssh_port": 31234,
        "dph_total": 0.2,
        "start_date": time.time() - 3600,
        "gpu_name": "RTX 3090",
        "num_gpus": 1,
        "ports": {"8000/tcp": [{"HostIp": "0.0.0.0", "HostPort": "40123"}]},
    }
    base.update(overrides)
    return base


# --------------------------------------------------------------------------- query


def test_query_body_defaults() -> None:
    body = OfferQuery(min_vram_gib=24, disk_gib=40.2).to_body()
    assert body["gpu_ram"] == {"gte": int(24 * 1024 * 0.99)}  # admits a 24564 MB 3090 Ti
    assert body["gpu_ram"]["gte"] <= 24564
    assert body["disk_space"] == {"gte": 41} and body["allocated_storage"] == 41
    assert body["type"] == "ondemand"
    assert body["cpu_arch"] == {"eq": "amd64"}
    assert body["compute_cap"] == {"gte": 750}
    assert body["verified"] == {"eq": True}
    assert body["order"] == [["dph_total", "asc"]]
    assert "dph_total" not in body and "gpu_name" not in body


def test_query_body_options() -> None:
    body = OfferQuery(
        gpu_names=["RTX_4090", "A100 SXM4"],
        countries=["us", "ca"],
        max_dph=0.5,
        interruptible=True,
        min_compute_cap=None,
        sort="reliability",
        num_gpus=2,
    ).to_body()
    assert body["gpu_name"] == {"in": ["RTX 4090", "A100 SXM4"]}  # spaces, not underscores
    assert body["geolocation"] == {"in": ["US", "CA"]}
    assert body["dph_total"] == {"lte": 0.5}
    assert body["type"] == "bid"
    assert "compute_cap" not in body
    assert body["order"] == [["reliability2", "desc"]]
    assert body["num_gpus"] == {"eq": 2}
    assert "gpu_ram" not in body


# --------------------------------------------------------------------------- models


def test_offer_model() -> None:
    o = Offer.model_validate(OFFER)
    assert o.vram_gib == pytest.approx(23.99, abs=0.01)
    assert o.country == "GB"
    assert o.reliability_score == 0.992
    assert o.gpu_label == "RTX 3090 Ti"
    assert Offer.model_validate({**OFFER, "num_gpus": 2}).gpu_label == "2x RTX 3090 Ti"


def test_instance_model() -> None:
    inst = Instance.model_validate(instance_json())
    assert inst.is_running and inst.status == "running"
    assert inst.direct_port(8000) == 40123
    assert inst.direct_port(22) is None
    assert inst.uptime_hours == pytest.approx(1.0, abs=0.01)
    assert inst.cost_so_far == pytest.approx(0.2, abs=0.01)
    creating = Instance.model_validate({"id": 1, "status_msg": "Pulling image\nmore"})
    assert creating.status == "Pulling image"
    assert Instance.model_validate({"id": 1, "ports": [8080]}).direct_port(8080) is None


def test_per_gpu_vram() -> None:
    e = sizing.estimate(40 * sizing.GIB, context=8192, params=70_000_000_000)
    assert sizing.per_gpu_vram_gib(e, 1) == e.vram_gib
    two = sizing.per_gpu_vram_gib(e, 2)
    assert e.vram_gib / 2 < two < e.vram_gib  # overhead is paid per GPU


def test_docker_env() -> None:
    assert docker_env({"HF_TOKEN": "hf_abc", "MODEL": "Qwen/Qwen2.5-7B"}, [8000]) == (
        "-e HF_TOKEN=hf_abc -e MODEL=Qwen/Qwen2.5-7B -p 8000:8000"
    )
    with pytest.raises(ValueError):
        docker_env({"BAD KEY": "x"}, [])
    with pytest.raises(ValueError):
        docker_env({"K": "has space"}, [])


# --------------------------------------------------------------------------- client


@respx.mock
def test_search_offers_posts_query() -> None:
    route = respx.post(f"{BASE_URL}/bundles/").mock(
        return_value=httpx.Response(200, json={"offers": [OFFER]})
    )
    with VastClient("K") as c:
        offers = c.search_offers(OfferQuery(min_vram_gib=24))
    assert [o.id for o in offers] == [123]
    assert json.loads(route.calls.last.request.content)["gpu_ram"]["gte"] > 0


@respx.mock
def test_get_offer_none_when_gone() -> None:
    respx.post(f"{BASE_URL}/bundles/").mock(return_value=httpx.Response(200, json={"offers": []}))
    with VastClient("K") as c:
        assert c.get_offer(123, 20) is None


@respx.mock
def test_create_instance_body_and_id() -> None:
    route = respx.put(f"{BASE_URL}/asks/123/").mock(
        return_value=httpx.Response(200, json={"success": True, "new_contract": 777})
    )
    with VastClient("K") as c:
        iid = c.create_instance(
            123,
            image="vllm/vllm-openai:latest",
            disk_gib=40.04,
            label="summon:x",
            env={"HF_TOKEN": "hf_x"},
            ports=[8000],
            onstart="echo hi",
        )
    assert iid == 777
    body = json.loads(route.calls.last.request.content)
    assert body == {
        "image": "vllm/vllm-openai:latest",
        "disk": 40.0,
        "label": "summon:x",
        "runtype": "ssh_direct",
        "env": "-e HF_TOKEN=hf_x -p 8000:8000",
        "cancel_unavail": True,
        "onstart": "echo hi",
    }


@respx.mock
@pytest.mark.parametrize("status", [404, 410])
def test_create_instance_offer_gone(status: int) -> None:
    respx.put(f"{BASE_URL}/asks/123/").mock(
        return_value=httpx.Response(status, json={"error": "no_such_ask", "msg": "gone"})
    )
    with VastClient("K") as c, pytest.raises(OfferUnavailableError):
        c.create_instance(123, disk_gib=10, label="summon:x")


@respx.mock
def test_create_instance_unsuccessful_body() -> None:
    respx.put(f"{BASE_URL}/asks/123/").mock(
        return_value=httpx.Response(200, json={"success": False})
    )
    with VastClient("K") as c, pytest.raises(ServiceError, match="did not create"):
        c.create_instance(123, disk_gib=10, label="summon:x")


@respx.mock
def test_get_instance_and_missing() -> None:
    respx.get(f"{BASE_URL}/instances/777/").mock(
        return_value=httpx.Response(200, json={"instances": instance_json()})
    )
    respx.get(f"{BASE_URL}/instances/888/").mock(
        return_value=httpx.Response(200, json={"instances": None})
    )
    respx.get(f"{BASE_URL}/instances/999/").mock(return_value=httpx.Response(404))
    with VastClient("K") as c:
        inst = c.get_instance(777)
        assert inst is not None and inst.ssh_port == 31234
        assert c.get_instance(888) is None
        assert c.get_instance(999) is None


@respx.mock
def test_list_instances_paginates_and_filters_by_label() -> None:
    url = f"{ROOT_URL}/api/v1/instances/"
    respx.get(url, params={"after_token": "t2"}).mock(
        return_value=httpx.Response(
            200, json={"instances": [instance_json(id=3, label="other")], "next_token": None}
        )
    )
    respx.get(url).mock(
        return_value=httpx.Response(
            200,
            json={
                "instances": [instance_json(id=1), instance_json(id=2, label=None)],
                "next_token": "t2",
            },
        )
    )
    with VastClient("K") as c:
        assert [i.id for i in c.list_instances()] == [1, 2, 3]
        assert [i.id for i in c.list_instances("summon:")] == [1]


@respx.mock
def test_destroy_and_set_state() -> None:
    respx.delete(f"{BASE_URL}/instances/777/").mock(
        return_value=httpx.Response(200, json={"success": True})
    )
    respx.delete(f"{BASE_URL}/instances/888/").mock(return_value=httpx.Response(404))
    state = respx.put(f"{BASE_URL}/instances/777/").mock(
        return_value=httpx.Response(200, json={"success": True})
    )
    with VastClient("K") as c:
        assert c.destroy_instance(777) is True
        assert c.destroy_instance(888) is False
        c.set_state(777, "stopped")
    assert json.loads(state.calls.last.request.content) == {"state": "stopped"}


@respx.mock
def test_logs_fetches_presigned_url_without_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(time, "sleep", lambda s: None)
    respx.put(f"{BASE_URL}/instances/request_logs/777/").mock(
        return_value=httpx.Response(
            200, json={"success": True, "result_url": "https://s3.example/logs/abc?sig=1"}
        )
    )
    s3 = respx.get("https://s3.example/logs/abc?sig=1").mock(
        side_effect=[httpx.Response(404), httpx.Response(200, text="line1\nline2\n")]
    )
    with VastClient("SECRET") as c:
        assert c.logs(777, tail=50) == "line1\nline2\n"
    assert s3.call_count == 2
    assert "Authorization" not in s3.calls.last.request.headers


@respx.mock
def test_wait_until_reports_and_times_out() -> None:
    states = iter(
        [
            instance_json(actual_status=None, status_msg="Pulling image"),
            instance_json(actual_status="loading"),
            instance_json(actual_status="running"),
        ]
    )
    respx.get(f"{BASE_URL}/instances/777/").mock(
        side_effect=lambda req: httpx.Response(200, json={"instances": next(states)})
    )
    seen: list[str] = []
    with VastClient("K") as c:
        inst = c.wait_until(
            777,
            lambda i: i.is_running,
            timeout_s=60,
            on_update=lambda i: seen.append(i.status),
            sleep=lambda s: None,
        )
    assert inst.is_running
    assert seen == ["Pulling image", "loading", "running"]


@respx.mock
def test_wait_until_disappeared_and_timeout() -> None:
    respx.get(f"{BASE_URL}/instances/1/").mock(return_value=httpx.Response(404))
    respx.get(f"{BASE_URL}/instances/2/").mock(
        return_value=httpx.Response(200, json={"instances": instance_json(actual_status="loading")})
    )
    with VastClient("K") as c:
        with pytest.raises(ServiceError, match="disappeared"):
            c.wait_until(1, lambda i: True, timeout_s=10, sleep=lambda s: None)
        with pytest.raises(ServiceError, match="not ready"):
            c.wait_until(2, lambda i: i.is_running, timeout_s=0, sleep=lambda s: None)


def test_instance_failure_detection() -> None:
    live_seen = Instance.model_validate(
        {
            "id": 1,
            "actual_status": "loading",
            "status_msg": "docker_build() error writing dockerfile",
        }
    )
    assert live_seen.failure == "docker_build() error writing dockerfile"
    pulling = Instance.model_validate(
        {"id": 1, "actual_status": "loading", "status_msg": "docker.io/vastai/base-image:cuda"}
    )
    assert pulling.failure is None
    exited = Instance.model_validate(
        {"id": 1, "actual_status": "exited", "intended_status": "running"}
    )
    assert exited.failure == "instance exited"
    stopped_on_purpose = Instance.model_validate(
        {"id": 1, "actual_status": "exited", "intended_status": "stopped"}
    )
    assert stopped_on_purpose.failure is None
    running = Instance.model_validate(
        {"id": 1, "actual_status": "running", "status_msg": "old error text"}
    )
    assert running.failure is None


@respx.mock
def test_wait_until_fails_fast_on_host_error() -> None:
    from summon.providers.vast.client import InstanceFailedError

    states = iter(
        [
            instance_json(actual_status="loading", status_msg="docker.io/vastai/base-image"),
            instance_json(
                actual_status="loading", status_msg="docker_build() error writing dockerfile"
            ),
        ]
    )
    respx.get(f"{BASE_URL}/instances/777/").mock(
        side_effect=lambda req: httpx.Response(200, json={"instances": next(states)})
    )
    with VastClient("K") as c, pytest.raises(InstanceFailedError, match="writing dockerfile"):
        c.wait_until(777, lambda i: i.is_running, timeout_s=600, sleep=lambda s: None)


def test_ssh_endpoints_prefer_direct() -> None:
    # shape captured from a live instance (runtype ssh_direct)
    inst = Instance.model_validate(
        {
            "id": 1,
            "actual_status": "running",
            "ssh_host": "ssh2.vast.ai",
            "ssh_port": 25252,
            "public_ipaddr": "1.208.108.242\n",
            "ports": {
                "22/tcp": [
                    {"HostIp": "0.0.0.0", "HostPort": "46871"},
                    {"HostIp": "::", "HostPort": "46871"},
                ]
            },
        }
    )
    assert inst.ssh_endpoints == [("1.208.108.242", 46871), ("ssh2.vast.ai", 25252)]
    proxy_only = Instance.model_validate({"id": 2, "ssh_host": "ssh2.vast.ai", "ssh_port": 1})
    assert proxy_only.ssh_endpoints == [("ssh2.vast.ai", 1)]
    assert Instance.model_validate({"id": 3}).ssh_endpoints == []


def test_query_excludes_failed_machines() -> None:
    body = OfferQuery(exclude_machine_ids=[7, 3, 7]).to_body()
    assert body["machine_id"] == {"notin": [3, 7]}
    assert "machine_id" not in OfferQuery().to_body()


def test_outbid_bid_instance_is_a_failure() -> None:
    # The fields Vast returned live for an interruptible RTX 4060 the dashboard showed as outbid.
    outbid = Instance.model_validate(
        {"id": 63010182, "actual_status": None, "cur_state": "stopped", "next_state": "stopped",
         "intended_status": "stopped", "status_msg": None, "is_bid": True}
    )  # fmt: skip
    assert outbid.outbid and outbid.status == "outbid"
    assert outbid.failure is not None and outbid.failure.startswith("outbid")
    scheduled = Instance.model_validate(
        {"id": 1, "actual_status": None, "cur_state": "running", "intended_status": "running",
         "is_bid": True}
    )  # fmt: skip
    assert not scheduled.outbid and scheduled.failure is None
    on_demand_stopped = Instance.model_validate(
        {"id": 1, "actual_status": "exited", "intended_status": "stopped", "is_bid": False}
    )
    assert not on_demand_stopped.outbid and on_demand_stopped.failure is None


@respx.mock
def test_wait_until_rides_out_rate_limits() -> None:
    responses = iter(
        [
            httpx.Response(429, json={"msg": "slow down"}),
            httpx.Response(429, json={"msg": "slow down"}),
            httpx.Response(200, json={"instances": instance_json(actual_status="running")}),
        ]
    )
    respx.get(f"{BASE_URL}/instances/777/").mock(side_effect=lambda req: next(responses))
    with VastClient("K") as c:
        inst = c.wait_until(777, lambda i: i.is_running, timeout_s=600, sleep=lambda s: None)
    assert inst.is_running


@respx.mock
def test_wait_until_gives_up_on_a_persistent_outage() -> None:
    route = respx.get(f"{BASE_URL}/instances/777/").mock(
        return_value=httpx.Response(429, json={"msg": "slow down"})
    )
    with VastClient("K") as c, pytest.raises(ServiceError, match="rate limit"):
        c.wait_until(777, lambda i: i.is_running, timeout_s=600, sleep=lambda s: None)
    assert route.call_count == 6
