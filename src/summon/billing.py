"""Balance, burn rate and what summon has spent.

Vast bills per second at each instance's ``dph_total``; costs here are estimates from
that rate and uptime (Vast's own invoice is the source of truth). The burn rate covers
every instance on the account, not just summon's: that is what drains the balance.
"""

from dataclasses import dataclass

from rich.console import Console

from summon.core import db
from summon.providers.vast.client import LABEL_PREFIX, VastClient
from summon.providers.vast.models import Instance


@dataclass(frozen=True)
class Account:
    credit: float | None
    instances: list[Instance]  # everything on the account

    @property
    def billing(self) -> list[Instance]:
        """Instances costing money: running ones, plus stopped ones (disk still bills)."""
        return [i for i in self.instances if i.dph_total]

    @property
    def summon(self) -> list[Instance]:
        return [i for i in self.billing if (i.label or "").startswith(LABEL_PREFIX)]

    @property
    def others(self) -> list[Instance]:
        return [i for i in self.billing if not (i.label or "").startswith(LABEL_PREFIX)]

    @property
    def burn(self) -> float:
        """$/hour right now, running instances only (stopped ones bill far less)."""
        return sum(i.dph_total or 0 for i in self.instances if i.is_running)

    @property
    def summon_burn(self) -> float:
        return sum(i.dph_total or 0 for i in self.summon if i.is_running)

    @property
    def hours_left(self) -> float | None:
        if self.credit is None or self.burn <= 0:
            return None
        return self.credit / self.burn


def account(client: VastClient) -> Account:
    return Account(client.current_user().available_credit, client.list_instances())


@dataclass(frozen=True)
class Spent:
    total: float
    deployments: int


def spent_by_summon() -> Spent:
    """Recorded final costs of destroyed deployments (estimates)."""
    costs = [d.cost_usd for d in db.list_all() if d.cost_usd]
    return Spent(sum(costs), len(costs))


def running_banner(console: Console, client: VastClient) -> None:
    """One line if summon instances are billing - shown before starting new work."""
    try:
        running = [
            i
            for i in client.list_instances(LABEL_PREFIX)
            if i.is_running or i.actual_status == "loading"
        ]
    except Exception:
        return
    if not running:
        return
    burn = sum(i.dph_total or 0 for i in running)
    names = ", ".join((i.label or str(i.id)).removeprefix(LABEL_PREFIX) for i in running)
    console.print(
        f"[yellow]Already billing:[/] {len(running)} summon instance"
        f"{'s' if len(running) > 1 else ''} ({names}) at ${burn:.3f}/hr. "
        "[dim]summon ls · summon destroy <name>[/]"
    )
