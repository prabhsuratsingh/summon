"""Response models for the Vast.ai REST API (https://docs.vast.ai/api-reference/).

Field names follow the live API, which differs from the published docs in places.
Unknown fields are dropped: ``/users/current/`` echoes the API key back, and it
should not linger in memory or end up in a log.
"""

import re
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict

_FAILURE = re.compile(r"\berror\b|\bfailed\b|no space left|manifest unknown", re.IGNORECASE)


class VastUser(BaseModel):
    """``GET /users/current/``."""

    model_config = ConfigDict(extra="ignore")

    id: int | None = None
    email: str | None = None
    username: str | None = None
    balance: float | None = None
    credit: float | None = None  # prepaid credit; not in the docs, returned by the live API

    @property
    def available_credit(self) -> float | None:
        """Prepaid credit if reported, otherwise the documented ``balance``."""
        return self.credit if self.credit is not None else self.balance

    @property
    def display_name(self) -> str:
        return self.email or self.username or f"user {self.id}"


class VastSshKey(BaseModel):
    """An SSH key. The live API uses ``public_key``; the docs show ``key`` for listings."""

    model_config = ConfigDict(extra="ignore")

    id: int
    key: str | None = None
    public_key: str | None = None

    @property
    def text(self) -> str:
        return self.public_key or self.key or ""


BID_MARGIN = 1.1  # bid 10% above the minimum
HOURS_PER_MONTH = 730  # Vast prices disk per GB-month


class Offer(BaseModel):
    """A rentable machine from ``POST /bundles/``. ``gpu_ram`` is per GPU, in MB."""

    model_config = ConfigDict(extra="ignore")

    id: int
    gpu_name: str
    num_gpus: int = 1
    gpu_ram: float = 0  # MB per GPU
    dph_total: float  # $/hour incl. storage for the disk size requested in the search
    dph_base: float | None = None
    storage_cost: float | None = None  # $/GB/month
    min_bid: float | None = None  # lowest interruptible price, $/hour
    inet_down: float | None = None  # Mbps
    inet_up: float | None = None
    inet_down_cost: float | None = None  # $/GB
    inet_up_cost: float | None = None
    disk_space: float | None = None  # GB available
    geolocation: str | None = None  # "Norway, NO"
    reliability2: float | None = None
    reliability: float | None = None
    cuda_max_good: float | None = None
    compute_cap: int | None = None  # 860 = sm_86
    dlperf: float | None = None
    gpu_mem_bw: float | None = None  # GB/s
    verification: str | None = None
    duration: float | None = None  # seconds the host lets you rent
    machine_id: int | None = None

    @property
    def vram_gib(self) -> float:
        """Per-GPU memory in GiB (Vast's MB are MiB)."""
        return self.gpu_ram / 1024

    @property
    def total_vram_gib(self) -> float:
        return self.vram_gib * self.num_gpus

    @property
    def reliability_score(self) -> float | None:
        return self.reliability2 if self.reliability2 is not None else self.reliability

    @property
    def country(self) -> str | None:
        if not self.geolocation:
            return None
        return self.geolocation.rsplit(",", 1)[-1].strip() or None

    @property
    def gpu_label(self) -> str:
        return f"{self.num_gpus}x {self.gpu_name}" if self.num_gpus > 1 else self.gpu_name

    def download_cost(self, nbytes: int | None) -> float:
        """What this host charges to download ``nbytes`` (Vast hosts set a $/GB rate)."""
        if not nbytes or not self.inet_down_cost:
            return 0.0
        return self.inet_down_cost * nbytes / 1e9

    def storage_dph(self, disk_gib: float) -> float | None:
        """$/hr for ``disk_gib`` of this machine's disk: what the instance costs while stopped."""
        if self.storage_cost is None:
            return None
        return self.storage_cost * disk_gib / HOURS_PER_MONTH

    def bid_price(self, margin: float = BID_MARGIN) -> float:
        """What to bid for an interruptible rental ($/hr for the machine, storage extra).

        A little above the minimum, so the next bidder at the minimum does not push us out.
        """
        return round((self.min_bid or self.dph_total) * margin, 4)

    def bid_dph_total(self, margin: float = BID_MARGIN) -> float:
        """$/hr including storage when renting at :meth:`bid_price` (from a ``type=bid``
        search, where ``dph_total`` is the minimum bid plus storage)."""
        return self.dph_total + self.bid_price(margin) - (self.min_bid or self.dph_total)


class Instance(BaseModel):
    """A rented machine, from ``GET /api/v1/instances/`` or ``GET /api/v0/instances/{id}/``."""

    model_config = ConfigDict(extra="ignore")

    id: int
    label: str | None = None
    actual_status: str | None = None  # "loading", "running", "exited", ... or None while creating
    cur_state: str | None = None
    intended_status: str | None = None
    next_state: str | None = None
    status_msg: str | None = None
    ssh_host: str | None = None
    ssh_port: int | None = None
    public_ipaddr: str | None = None
    ports: Any = None  # shape differs between endpoints; read through direct_port()
    dph_total: float | None = None
    start_date: float | None = None  # epoch seconds
    gpu_name: str | None = None
    num_gpus: int | None = None
    gpu_ram: float | None = None
    image_uuid: str | None = None
    disk_space: float | None = None
    geolocation: str | None = None
    machine_id: int | None = None
    is_bid: bool | None = None  # interruptible rental

    @property
    def is_running(self) -> bool:
        return self.actual_status == "running"

    @property
    def started_at(self) -> datetime | None:
        return datetime.fromtimestamp(self.start_date, tz=UTC) if self.start_date else None

    @property
    def uptime_hours(self) -> float:
        if not self.start_date:
            return 0.0
        return max(0.0, (datetime.now(tz=UTC).timestamp() - self.start_date) / 3600)

    @property
    def cost_so_far(self) -> float:
        """Estimate: hourly price x hours since start (Vast bills per second)."""
        return (self.dph_total or 0.0) * self.uptime_hours

    @property
    def outbid(self) -> bool:
        """An interruptible instance someone outbid. Seen live: ``is_bid`` with
        ``cur_state``/``intended_status`` "stopped", ``actual_status`` empty, no message -
        the dashboard shows "outbid". summon never stops instances itself."""
        if not self.is_bid or self.is_running:
            return False
        return "stopped" in (self.cur_state, self.intended_status)

    @property
    def status(self) -> str:
        if self.outbid:
            return "outbid"
        if self.actual_status:
            return self.actual_status
        return self.status_msg.split("\n")[0][:40] if self.status_msg else "creating"

    @property
    def failure(self) -> str | None:
        """The host's error message if startup failed, else None.

        Seen live: ``actual_status="loading"`` with ``status_msg="docker_build() error
        writing dockerfile"`` - the instance never recovers but keeps billing.
        """
        if self.is_running:
            return None
        if self.outbid:
            return "outbid: someone bid more for this GPU, so Vast stopped the instance"
        msg = (self.status_msg or "").strip()
        if _FAILURE.search(msg):
            return msg.splitlines()[0][:200]
        if self.actual_status in ("exited", "offline") and self.intended_status == "running":
            return f"instance {self.actual_status}" + (f": {msg[:150]}" if msg else "")
        return None

    @property
    def ssh_endpoints(self) -> list[tuple[str, int]]:
        """``(host, port)`` routes for SSH, best first.

        Direct (machine's public IP + mapped port 22) skips Vast's proxy; seen live, the
        proxy (``sshN.vast.ai``) refused connections for ~30 s after "running".
        """
        routes: list[tuple[str, int]] = []
        direct = self.direct_port(22)
        if self.public_ipaddr and direct:
            routes.append((self.public_ipaddr.strip(), direct))
        if self.ssh_host and self.ssh_port:
            routes.append((self.ssh_host, self.ssh_port))
        return routes

    def direct_port(self, container_port: int) -> int | None:
        """Public host port mapped to ``container_port``, if the ports map is present."""
        if not isinstance(self.ports, dict):
            return None
        mappings = self.ports.get(f"{container_port}/tcp") or []
        for m in mappings:
            if isinstance(m, dict) and m.get("HostPort"):
                return int(m["HostPort"])
        return None
