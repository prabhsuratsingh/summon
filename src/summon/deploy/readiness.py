"""How long an offer takes to become usable, and what the first hour really costs.

The cheapest $/hr offer is often not the cheapest way to start chatting: its host may
take half an hour to pull the engine image and download the weights, all of it billed.
Seen live: DeepSeek-R1-Distill-Qwen-32B (65 GB) at 21 MB/s - over 50 minutes of setup on
a host that passed the 300 Mbps search filter.

These are estimates from the host's advertised speed (Vast's ``inet_down`` speed test),
not promises. Shown with a "~" in the UI.
"""

from dataclasses import dataclass

from summon.providers.vast.models import Offer

# Share of the advertised speed a download actually gets. Hugging Face and Docker
# Hub transfers rarely reach the speed-test number; 0.5 fits what we measured (a
# 4.85 Gbps host gave ~330 MB/s = 0.55; slow hosts land lower).
NET_EFFICIENCY = 0.5
MAX_RATE = 400e6  # bytes/s; fastest download seen on any host
BOOT_S = 60.0  # scheduling, container start, SSH
# Docker pulls and unpacks far slower than the network allows on typical hosts. Measured
# for the 10 GB vLLM image: 4 min on a good host, 11 and 20 min on two cheap RTX 3060s
# (900+ Mbps) - against "~3 min" from their network speed alone.
IMAGE_RATE = 20e6  # bytes/s, at most
LOAD_RATE = 1.5e9  # bytes/s from local disk into GPU memory (plus warm-up below)
WARMUP_S = 45.0  # KV cache allocation, CUDA graphs
CHAT_HOURS = 1.0  # the "first hour" the ranking prices in


def download_rate(offer: Offer) -> float | None:
    """Expected bytes/s for large downloads on this host, or None if unknown."""
    if not offer.inet_down:
        return None
    return min(offer.inet_down * 1e6 / 8 * NET_EFFICIENCY, MAX_RATE)


@dataclass(frozen=True)
class Estimate:
    setup_s: float  # rent -> ready
    download_s: float  # the weights alone (the stall/slow checks look at this part)
    dph: float  # $/hr used
    fees: float  # one-off download charges: image + weights

    @property
    def first_hour_cost(self) -> float:
        """Setup time (billed) + one hour of chat + download fees."""
        return self.dph * (self.setup_s / 3600 + CHAT_HOURS) + self.fees


def start_seconds(offer: Offer, image_bytes: float) -> float:
    """Rent -> engine image running: the part a race (``--race``) is decided on."""
    return BOOT_S + image_bytes / _image_rate(offer)


def _image_rate(offer: Offer) -> float:
    return min(download_rate(offer) or 300e6 / 8 * NET_EFFICIENCY, IMAGE_RATE)


def estimate(offer: Offer, dph: float, image_bytes: float, weights_bytes: int | None) -> Estimate:
    weights = float(weights_bytes or 0)
    rate = download_rate(offer) or 300e6 / 8 * NET_EFFICIENCY  # the search filter's floor
    download_s = weights / rate
    setup_s = start_seconds(offer, image_bytes) + download_s + weights / LOAD_RATE + WARMUP_S
    fees = offer.download_cost(int(image_bytes + weights))
    return Estimate(setup_s=setup_s, download_s=download_s, dph=dph, fees=fees)


def rank(
    offers: list[Offer],
    estimates: dict[int, Estimate],
    max_download_s: float | None = None,
) -> tuple[list[Offer], int]:
    """Offers by first-hour cost (cheapest real start first), dropping those whose weight
    download would take longer than ``max_download_s`` - unless that would drop them all.
    Returns ``(ranked offers, how many were dropped as too slow)``."""
    ordered = sorted(offers, key=lambda o: (estimates[o.id].first_hour_cost, o.dph_total))
    if max_download_s is None:
        return ordered, 0
    fast = [o for o in ordered if estimates[o.id].download_s <= max_download_s]
    if not fast:
        return ordered, 0
    return fast, len(ordered) - len(fast)


def human_duration(seconds: float) -> str:
    minutes = round(seconds / 60)
    if minutes < 60:
        return f"{max(minutes, 1)} min"
    return f"{minutes // 60} h {minutes % 60:02d}"
