"""Builds the JSON body for ``POST /api/v0/bundles/`` (offer search).

All Vast field names and units live here, so API changes stay in one place.
Body format: ``{"<field>": {"<op>": value}, ..., "order": [[field, dir]], "limit": n}``
with ops eq, neq, gt, gte, lt, lte, in, notin.
"""

import math
from dataclasses import dataclass, field
from typing import Any, Literal

# Vast reports per-GPU memory in MB and some cards come in slightly under their
# nominal size (an RTX 3090 Ti reports 24564 MB, a hair under 24 GiB).
VRAM_SLACK = 0.99

SortKey = Literal["price", "reliability", "download", "dlperf"]
_SORT_FIELDS: dict[str, tuple[str, str]] = {
    "price": ("dph_total", "asc"),
    "reliability": ("reliability2", "desc"),
    "download": ("inet_down", "desc"),
    "dlperf": ("dlperf_per_dphtotal", "desc"),
}


@dataclass
class OfferQuery:
    min_vram_gib: float = 0.0  # per GPU
    num_gpus: int = 1
    disk_gib: float = 40.0  # disk to allocate; also prices storage into dph_total
    max_dph: float | None = None
    min_reliability: float = 0.98
    min_inet_down_mbps: float = 300.0
    min_cuda: float | None = None
    min_compute_cap: int | None = 750  # vLLM/SGLang need >= sm_70/sm_75; Turing+ by default
    gpu_names: list[str] = field(default_factory=list)  # e.g. ["RTX 4090", "A100 SXM4"]
    countries: list[str] = field(default_factory=list)  # 2-letter codes
    exclude_countries: list[str] = field(default_factory=list)  # ignored when countries is set
    exclude_machine_ids: list[int] = field(default_factory=list)  # hosts that failed us
    interruptible: bool = False
    verified: bool = True
    sort: SortKey = "price"
    limit: int = 20

    def to_body(self) -> dict[str, Any]:
        body: dict[str, Any] = {
            "rentable": {"eq": True},
            "rented": {"eq": False},
            "num_gpus": {"eq": self.num_gpus},
            # Engine images are x86-64; ARM hosts (GB10/GB200 "superchips") would not run them.
            "cpu_arch": {"eq": "amd64"},
            "disk_space": {"gte": math.ceil(self.disk_gib)},
            "reliability2": {"gte": self.min_reliability},
            "inet_down": {"gte": self.min_inet_down_mbps},
            "allocated_storage": math.ceil(self.disk_gib),
            "type": "bid" if self.interruptible else "ondemand",
            "order": [list(_SORT_FIELDS[self.sort])],
            "limit": self.limit,
        }
        if self.verified:
            body["verified"] = {"eq": True}
        if self.min_vram_gib > 0:
            body["gpu_ram"] = {"gte": int(self.min_vram_gib * 1024 * VRAM_SLACK)}
        if self.max_dph is not None:
            body["dph_total"] = {"lte": self.max_dph}
        if self.min_cuda is not None:
            body["cuda_max_good"] = {"gte": self.min_cuda}
        if self.min_compute_cap is not None:
            body["compute_cap"] = {"gte": self.min_compute_cap}
        if self.gpu_names:
            # REST uses the display names with spaces ("RTX 4090"); "RTX_4090" matches nothing.
            body["gpu_name"] = {"in": [n.replace("_", " ") for n in self.gpu_names]}
        if self.countries:
            body["geolocation"] = {"in": [c.upper() for c in self.countries]}
        elif self.exclude_countries:
            body["geolocation"] = {"notin": [c.upper() for c in self.exclude_countries]}
        if self.exclude_machine_ids:
            body["machine_id"] = {"notin": sorted(set(self.exclude_machine_ids))}
        return body
