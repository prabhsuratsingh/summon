"""Fakes for deploy tests: a scripted Vast client, SSH runner and tunnel."""

import subprocess
from collections.abc import Callable
from typing import Any, ClassVar

from summon.core import db
from summon.deploy.remote import SshTarget
from summon.engines.base import Phase
from summon.hub.inspect import Access, ModelDetails
from summon.providers.vast.client import InstanceFailedError
from summon.providers.vast.models import Instance, Offer, VastUser
from summon.providers.vast.query import OfferQuery
from summon.sizing import ArchConfig


def details(repo_id: str = "Qwen/Qwen2.5-0.5B-Instruct", **overrides: Any) -> ModelDetails:
    base: dict[str, Any] = {
        "repo_id": repo_id,
        "fmt": "safetensors",
        "quant": "BF16",
        "params": 494_000_000,
        "gated": False,
        "access": Access.OK,
        "license": "apache-2.0",
        "base_model": None,
        "weights_bytes": 988_000_000,
        "arch": ArchConfig(num_layers=24, num_kv_heads=2, head_dim=64, max_context=32768),
        "max_context": 32768,
    }
    base.update(overrides)
    return ModelDetails(**base)


def offer(id: int = 1, machine_id: int = 100, dph: float = 0.1, **kw: Any) -> Offer:
    data: dict[str, Any] = {
        "id": id,
        "gpu_name": "RTX 3060",
        "gpu_ram": 12288,
        "dph_total": dph,
        "machine_id": machine_id,
        "geolocation": "Spain, ES",
        "reliability2": 0.995,
        "inet_down": 900,
        "cuda_max_good": 13.0,
    }
    data.update(kw)
    return Offer.model_validate(data)


def instance(id: int, **kw: Any) -> Instance:
    data: dict[str, Any] = {
        "id": id,
        "label": "summon:x",
        "actual_status": "running",
        "public_ipaddr": "1.2.3.4",
        "ports": {"22/tcp": [{"HostIp": "0.0.0.0", "HostPort": "40022"}]},
        "ssh_host": "ssh1.vast.ai",
        "ssh_port": 20000,
        "dph_total": 0.1,
    }
    data.update(kw)
    return Instance.model_validate(data)


class FakeVast:
    """Records every paid action; instances come up running unless told to fail."""

    def __init__(self, offers: list[Offer] | None = None, credit: float = 10.0) -> None:
        self.offers = offers if offers is not None else [offer(1, 100), offer(2, 200, 0.12)]
        self.credit = credit
        self.queries: list[OfferQuery] = []
        self.created: list[dict[str, Any]] = []
        self.destroyed: list[int] = []
        self.instances: dict[int, Instance] = {}
        self.fail_offers: set[int] = set()  # offers whose instance fails on the host
        self._next_id = 5000

    def close(self) -> None:
        pass

    def search_offers(self, query: OfferQuery) -> list[Offer]:
        self.queries.append(query)
        return [o for o in self.offers if o.machine_id not in query.exclude_machine_ids]

    def get_offer(
        self, offer_id: int, disk_gib: float, interruptible: bool = False
    ) -> Offer | None:
        return next((o for o in self.offers if o.id == offer_id), None)

    def current_user(self) -> VastUser:
        return VastUser(id=1, credit=self.credit)

    def create_instance(self, offer_id: int, **kw: Any) -> int:
        self._next_id += 1
        self.created.append({"offer_id": offer_id, "id": self._next_id, **kw})
        status = "loading" if offer_id in self.fail_offers else "running"
        msg = "docker_build() error writing dockerfile" if offer_id in self.fail_offers else ""
        self.instances[self._next_id] = instance(
            self._next_id, actual_status=status, status_msg=msg, label=kw.get("label")
        )
        return self._next_id

    def get_instance(self, instance_id: int) -> Instance | None:
        return self.instances.get(instance_id)

    def list_instances(self, label_prefix: str | None = None) -> list[Instance]:
        out = list(self.instances.values())
        if label_prefix:
            out = [i for i in out if (i.label or "").startswith(label_prefix)]
        return out

    def destroy_instance(self, instance_id: int) -> bool:
        self.destroyed.append(instance_id)
        return self.instances.pop(instance_id, None) is not None

    def wait_until(
        self,
        instance_id: int,
        predicate: Callable[[Instance], bool],
        *,
        timeout_s: float,
        poll_s: float = 5.0,
        on_update: Callable[[Instance], None] | None = None,
        sleep: Callable[[float], None] = lambda s: None,
    ) -> Instance:
        inst = self.instances[instance_id]
        if on_update:
            on_update(inst)
        if inst.failure:
            raise InstanceFailedError(f"Instance {instance_id} failed on the host: {inst.failure}")
        assert predicate(inst)
        return inst


class FakeSsh:
    """Answers ``echo ok`` and the engine status command from a script of log states."""

    def __init__(self, logs: list[str], connect_failures: int = 0) -> None:
        self.logs = list(logs)
        self.connect_failures = connect_failures
        self.commands: list[tuple[str, str]] = []

    def __call__(
        self, target: SshTarget, command: str, timeout: float = 30
    ) -> "subprocess.CompletedProcess[str]":
        self.commands.append((target.host, command))
        if command == "echo ok":
            if self.connect_failures > 0:
                self.connect_failures -= 1
                return subprocess.CompletedProcess([], 255, "", "Connection refused")
            return subprocess.CompletedProcess([], 0, "ok\n", "")
        out = self.logs.pop(0) if len(self.logs) > 1 else self.logs[0]
        return subprocess.CompletedProcess([], 0, out, "")


class FakeTunnel:
    instances: ClassVar[list["FakeTunnel"]] = []

    def __init__(self, target: SshTarget, remote_port: int, local_port: int | None = None) -> None:
        self.target = target
        self.remote_port = remote_port
        self.local_port = local_port or 18000
        self.closed = False
        FakeTunnel.instances.append(self)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.local_port}"

    def open(self) -> "FakeTunnel":
        return self

    def ensure(self) -> "FakeTunnel":
        return self

    def close(self) -> None:
        self.closed = True


def status(log: str, exit_code: int | None = None, exists: bool = True) -> str:
    """Stdout of the orchestrator's status command."""
    marks = "\n__SUMMON_LOG__" if exists else ""
    return f"{log}{marks}\n__SUMMON_EXIT__={'' if exit_code is None else exit_code}\n"


def new_deployment(name: str = "qwen-0001") -> db.Deployment:
    return db.insert(
        db.Deployment(
            name=name,
            model_id="Qwen/Qwen2.5-0.5B-Instruct",
            engine="vllm",
            served_name="Qwen/Qwen2.5-0.5B-Instruct",
            context=8192,
            remote_port=8000,
            status=Phase.CREATING.value,
            created_at=db.now(),
        )
    )
