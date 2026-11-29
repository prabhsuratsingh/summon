"""Faster starts: ranking offers by time to ready, skipping duplicate weights, racing hosts."""

from typing import Any

import pytest
from deploy_fakes import FakeSsh, FakeVast, details, instance, new_deployment, offer, status
from rich.console import Console
from test_orchestrator import SPEC, make

from summon.core import db
from summon.deploy import readiness
from summon.deploy.orchestrator import DeployError, Timeouts
from summon.engines.base import DeploySpec
from summon.engines.sglang import SglangEngine
from summon.engines.vllm import VllmEngine
from summon.hub.inspect import duplicate_weights
from summon.providers.vast.client import OfferUnavailableError
from summon.ui import deploy_wizard as w

GB = 1e9

# --------------------------------------------------------------------------- ranking


def test_slow_cheap_host_ranks_below_a_fast_one_for_big_weights() -> None:
    slow = offer(1, dph=1.28, inet_down=641)  # the live case: ~34 min to ready
    fast = offer(2, dph=1.51, inet_down=4985)
    est = {o.id: readiness.estimate(o, o.dph_total, 10 * GB, int(65 * GB)) for o in (slow, fast)}
    assert est[1].setup_s > 30 * 60 and est[2].setup_s < est[1].setup_s / 2
    ranked, dropped = readiness.rank([slow, fast], est)
    assert [o.id for o in ranked] == [2, 1] and dropped == 0


def test_small_models_still_rank_by_price() -> None:
    cheap = offer(1, dph=0.10, inet_down=400)
    dear = offer(2, dph=0.20, inet_down=5000)
    est = {o.id: readiness.estimate(o, o.dph_total, 2.6 * GB, int(0.5 * GB)) for o in (cheap, dear)}
    assert [o.id for o in readiness.rank([dear, cheap], est)[0]] == [1, 2]


def test_hosts_too_slow_for_the_weights_are_hidden_unless_none_are_left() -> None:
    slow = offer(1, inet_down=300)
    fast = offer(2, inet_down=3000)
    est = {o.id: readiness.estimate(o, 0.5, 10 * GB, int(65 * GB)) for o in (slow, fast)}
    assert readiness.rank([slow, fast], est, max_download_s=45 * 60) == ([fast], 1)
    assert readiness.rank([slow], est, max_download_s=45 * 60) == ([slow], 0)


def test_download_fees_count_in_the_first_hour() -> None:
    free = offer(1, dph=0.5, inet_down=2000)
    fee = offer(2, dph=0.5, inet_down=2000, inet_down_cost=0.04)  # $/GB, Vast's max seen
    e_free = readiness.estimate(free, 0.5, 10 * GB, int(65 * GB))
    e_fee = readiness.estimate(fee, 0.5, 10 * GB, int(65 * GB))
    assert e_fee.first_hour_cost - e_free.first_hour_cost == pytest.approx(0.04 * 75)


def test_human_duration() -> None:
    assert readiness.human_duration(20) == "1 min"
    assert readiness.human_duration(7 * 60) == "7 min"
    assert readiness.human_duration(95 * 60) == "1 h 35"


# --------------------------------------------------------------------------- duplicates


def test_mistral_consolidated_copy_is_a_duplicate() -> None:
    files = [
        ("consolidated.safetensors", 14),
        ("model-00001-of-00002.safetensors", 9),
        ("model-00002-of-00002.safetensors", 5),
        ("tokenizer.json", 1),
    ]
    assert duplicate_weights(files) == (["consolidated*.safetensors"], 14)


def test_subfolder_weights_are_duplicates_but_mistral_only_repos_are_not() -> None:
    files = [("model.safetensors", 10), ("original/model.safetensors", 10), ("x/a.json", 1)]
    assert duplicate_weights(files) == (["original/*"], 10)
    assert duplicate_weights([("consolidated.safetensors", 14)]) == ([], 0)
    assert duplicate_weights([("model.safetensors", 3), ("original/c.pth", 3)]) == ([], 0)


def spec(**kw: Any) -> DeploySpec:
    return DeploySpec(
        repo_id="mistralai/Mistral-7B-Instruct-v0.3", served_name="m", context=8192,
        num_gpus=1, api_key="k", **kw,
    )  # fmt: skip


def test_sglang_predownloads_only_the_shards_when_the_repo_has_duplicates() -> None:
    script = SglangEngine().onstart(spec(skip_patterns=("consolidated*.safetensors",)))
    local = "/workspace/huggingface/local/mistralai/Mistral-7B-Instruct-v0.3"
    assert "snapshot_download" in script and "'consolidated*.safetensors'" in script
    assert "'*.bin'" in script  # other formats are not fetched either
    assert f"&& python3 -m sglang.launch_server --model-path {local}" in script


def test_sglang_and_vllm_download_normally_without_duplicates() -> None:
    assert "snapshot_download" not in SglangEngine().onstart(spec())
    assert "--model-path mistralai/Mistral-7B-Instruct-v0.3" in SglangEngine().onstart(spec())
    # vLLM picks files from the shard index itself
    assert "snapshot_download" not in VllmEngine().onstart(
        spec(skip_patterns=("consolidated*.safetensors",))
    )


# --------------------------------------------------------------------------- racing


class RaceVast(FakeVast):
    """Instances start "loading" and come up after ``up_after[offer_id]`` polls
    (None: the host fails)."""

    def __init__(self, up_after: dict[int, int | None], **kw: Any) -> None:
        super().__init__(**kw)
        self.up_after = up_after
        self.polls: dict[int, int] = {}
        self.offer_of: dict[int, int] = {}
        self.unavailable: set[int] = set()

    def create_instance(self, offer_id: int, **kw: Any) -> int:
        if offer_id in self.unavailable:
            raise OfferUnavailableError(f"Offer {offer_id} is no longer available")
        iid = super().create_instance(offer_id, **kw)
        self.offer_of[iid] = offer_id
        self.instances[iid] = instance(iid, actual_status="loading", status_msg="pulling image")
        return iid

    def get_instance(self, instance_id: int) -> Any:
        inst = self.instances.get(instance_id)
        if inst is None:
            return None
        n = self.polls[instance_id] = self.polls.get(instance_id, 0) + 1
        after = self.up_after.get(self.offer_of[instance_id], 0)
        if after is None:
            return instance(instance_id, actual_status="loading", status_msg="error: docker_build")
        if n > after:
            self.instances[instance_id] = instance(instance_id)
        return self.instances[instance_id]

    def wait_until(self, instance_id: int, predicate: Any, **kw: Any) -> Any:
        self.get_instance(instance_id)  # the plain path: one poll brings it up
        return super().wait_until(instance_id, predicate, **kw)


def ids(vast: RaceVast, offer_id: int) -> int:
    return next(i for i, o in vast.offer_of.items() if o == offer_id)


def race(vast: RaceVast, spares: list[Any]) -> tuple[db.Deployment, Any]:
    orch, seen = make(vast, FakeSsh([status("INFO: Application startup complete.")]))
    dep = new_deployment()
    running = orch.run(dep, SPEC, offer(1, machine_id=100, dph=0.30), 40, spares)
    return dep, (running, seen)


def test_a_faster_spare_wins_and_the_original_is_destroyed() -> None:
    vast = RaceVast({1: 30, 2: 2})
    dep, (running, seen) = race(vast, [offer(2, machine_id=200, dph=0.36, geolocation="Japan, JP")])
    winner = ids(vast, 2)
    assert vast.destroyed == [ids(vast, 1)]
    stored = db.get(dep.name)
    assert stored is not None and stored.instance_id == winner == running.deployment.instance_id
    assert stored.machine_id == 200 and stored.dph == pytest.approx(0.36)
    assert stored.cost_usd is not None and stored.cost_usd > 0  # the loser's minutes
    assert all(c["label"] == "summon:qwen-0001" for c in vast.created)
    assert any("won the race" in d for _, d in seen)


def test_when_the_original_wins_the_spares_are_destroyed() -> None:
    vast = RaceVast({1: 1, 2: 20, 3: 20})
    dep, _ = race(vast, [offer(2, machine_id=200), offer(3, machine_id=300)])
    assert sorted(vast.destroyed) == sorted([ids(vast, 2), ids(vast, 3)])
    stored = db.get(dep.name)
    assert stored is not None and stored.instance_id == ids(vast, 1)


def test_a_failing_host_drops_out_and_the_other_still_wins() -> None:
    vast = RaceVast({1: None, 2: 3})
    dep, _ = race(vast, [offer(2, machine_id=200)])
    stored = db.get(dep.name)
    assert stored is not None and stored.instance_id == ids(vast, 2)
    assert vast.destroyed == [ids(vast, 1)]


def test_when_every_host_fails_spares_go_and_the_caller_owns_the_original() -> None:
    vast = RaceVast({1: None, 2: None})
    orch, _ = make(vast, FakeSsh([status("")]), timeouts=Timeouts(poll_s=5))
    dep = new_deployment()
    with pytest.raises(DeployError, match="None of the 2 hosts started") as info:
        orch.run(dep, SPEC, offer(1, machine_id=100), 40, [offer(2, machine_id=200)])
    assert info.value.host_problem
    assert vast.destroyed == [ids(vast, 2)]  # the wizard destroys dep's own instance
    assert dep.instance_id == ids(vast, 1)


def test_ctrl_c_during_the_race_destroys_the_spares() -> None:
    vast = RaceVast({1: 50, 2: 50})
    orch, _ = make(vast, FakeSsh([status("")]))

    def interrupt(_: float) -> None:
        raise KeyboardInterrupt

    orch.sleep = interrupt
    dep = new_deployment()
    with pytest.raises(KeyboardInterrupt):
        orch.run(dep, SPEC, offer(1, machine_id=100), 40, [offer(2, machine_id=200)])
    assert vast.destroyed == [ids(vast, 2)] and dep.instance_id == ids(vast, 1)


def test_no_spare_could_be_rented_means_a_normal_deploy() -> None:
    vast = RaceVast({1: 0})
    vast.unavailable = {2}
    race(vast, [offer(2, machine_id=200)])
    assert vast.destroyed == [] and len(vast.created) == 1


def test_spares_come_from_other_machines_and_offer_flag_disables_racing() -> None:
    vast = FakeVast(offers=[offer(1, 100), offer(2, 200, 0.12), offer(3, 100, 0.11)])
    plan = w.make_plan(details(), VllmEngine(), 8192, 1)
    opts = w.DeployOptions(race=3)
    console = Console(quiet=True)
    spares = w.pick_spares(console, vast, plan, opts, 2.0, offer(1, 100), [])  # type: ignore[arg-type]
    assert [o.id for o in spares] == [2]  # offer 3 is on the chosen machine
    assert w.race_size(w.DeployOptions(race=3, offer_id=9)) == 1
    assert w.race_size(w.DeployOptions()) == 1  # default: no race


# --------------------------------------------------------------------------- countries


def test_china_is_excluded_by_default_unless_asked_for() -> None:
    from summon.core import config
    from summon.providers.vast.query import OfferQuery

    excluded = config.load().deploy.exclude_countries
    assert excluded == ["CN"]
    body = OfferQuery(exclude_countries=excluded).to_body()
    assert body["geolocation"] == {"notin": ["CN"]}
    body = OfferQuery(countries=["cn"], exclude_countries=excluded).to_body()
    assert body["geolocation"] == {"in": ["CN"]}  # --country wins
    assert "geolocation" not in OfferQuery().to_body()


def test_wizard_search_leaves_out_excluded_countries() -> None:
    vast = FakeVast()
    plan = w.make_plan(details(), VllmEngine(), 8192, 1)
    w.choose_offer(Console(quiet=True), None, vast, plan, w.DeployOptions(yes=True), 2.0, [])  # type: ignore[arg-type]
    assert vast.queries[-1].exclude_countries == ["CN"]


def test_exclude_countries_setting_parses_lists_and_off() -> None:
    from summon.core import config

    config.set_value("deploy.exclude_countries", "cn, ru")
    assert config.load().deploy.exclude_countries == ["CN", "RU"]
    config.set_value("deploy.exclude_countries", "off")
    assert config.load().deploy.exclude_countries == []
    config.set_value("deploy.exclude_countries", "none")
    assert config.load().deploy.exclude_countries == ["CN"]
