"""``summon credits``: balance, burn rate, hours left, what summon has spent."""

from typing import Annotated

import typer
from rich.table import Table

from summon import billing
from summon.core import config
from summon.providers.vast.client import LABEL_PREFIX
from summon.providers.vast.session import client_from_secrets
from summon.ui.cli_support import JSON_HELP, console, emit_json, friendly_errors


def credits(
    json_: Annotated[bool, typer.Option("--json", help=JSON_HELP)] = False,
) -> None:
    """Show Vast.ai balance, burn rate and hours left."""
    with client_from_secrets() as client, console.status("Checking Vast.ai..."):
        acct = billing.account(client)
    settings = config.load()
    if json_:
        spent = billing.spent_by_summon()
        emit_json(
            {
                "balance": acct.credit,
                "burn_per_hour": round(acct.burn, 4),
                "summon_burn_per_hour": round(acct.summon_burn, 4),
                "hours_left": acct.hours_left,
                "spent_by_summon": {
                    "total": round(spent.total, 4),
                    "deployments": spent.deployments,
                },
                "billing_instances": [
                    {
                        "id": i.id,
                        "label": i.label,
                        "summon": (i.label or "").startswith(LABEL_PREFIX),
                        "gpu": i.gpu_name,
                        "status": i.status,
                        "dph_total": i.dph_total,
                        "uptime_hours": round(i.uptime_hours, 4),
                        "cost_so_far": round(i.cost_so_far, 4),
                    }
                    for i in acct.billing
                ],
            }
        )
        return

    if acct.billing:
        table = Table(title="Instances costing money", header_style="bold")
        table.add_column("Instance")
        table.add_column("GPU")
        table.add_column("Status")
        table.add_column("$/hr", justify="right")
        table.add_column("Uptime", justify="right")
        table.add_column("Cost so far", justify="right")
        for i in acct.billing:
            mine = (i.label or "").startswith(LABEL_PREFIX)
            name = (i.label or str(i.id)).removeprefix(LABEL_PREFIX) if mine else (i.label or "-")
            table.add_row(
                f"{name} [dim]({i.id}{'' if mine else ', not summon'})[/]",
                i.gpu_name or "-",
                i.status,
                f"${i.dph_total or 0:.3f}",
                f"{i.uptime_hours:.1f} h",
                f"${i.cost_so_far:.2f}",
            )
        console.print(table)

    credit = "?" if acct.credit is None else f"${acct.credit:.2f}"
    low = acct.credit is not None and acct.credit < settings.budget.min_balance
    console.print(f"Balance      : [bold {'red' if low else 'green'}]{credit}[/]")
    burn = f"${acct.burn:.3f}/hr"
    if acct.others and acct.summon_burn != acct.burn:
        other = acct.burn - acct.summon_burn
        burn += f"  (summon ${acct.summon_burn:.3f}/hr, other instances ${other:.3f}/hr)"
    console.print(f"Burn rate    : {burn}")
    if acct.hours_left is not None:
        console.print(f"Credit lasts : ≈ {acct.hours_left:.1f} h at this rate")
    else:
        console.print("Credit lasts : nothing is running")
    spent = billing.spent_by_summon()
    if spent.deployments:
        console.print(
            f"Spent via summon: ≈ ${spent.total:.2f} over {spent.deployments} finished "
            "deployment" + ("s" if spent.deployments != 1 else "")
        )
    if low:
        console.print(
            f"[yellow]Below your ${settings.budget.min_balance:.2f} warning level.[/] "
            "Top up at https://cloud.vast.ai/billing/"
        )
    if acct.others:
        console.print(
            "[dim]Instances not created by summon are listed for the burn rate only; "
            "summon never destroys them.[/]"
        )


def register(app: typer.Typer) -> None:
    app.command()(friendly_errors(credits))
