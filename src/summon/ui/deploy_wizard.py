"""``summon deploy``: model -> engine -> context -> GPU -> confirm -> deploy -> ready.

Paid steps are guarded: nothing is rented before the cost confirmation, a failed or
interrupted deploy asks before leaving an instance running, and only the instance this
deploy created is ever destroyed.
"""

import contextlib
import math
import sys
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta

import httpx
from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from summon import billing, sizing
from summon.core import config, db, secrets
from summon.core.errors import SummonError
from summon.deploy import health, readiness
from summon.deploy.orchestrator import (
    DeployError,
    Orchestrator,
    Running,
    Timeouts,
    new_api_key,
    new_name,
    watchdog_status,
)
from summon.engines import registry
from summon.engines.base import Compat, DeploySpec, Engine, Phase
from summon.hub import client as hub_client
from summon.hub.inspect import (
    Access,
    GgufVariant,
    ModelDetails,
    inspect_model,
    instruct_candidates,
)
from summon.providers.vast.client import OfferUnavailableError, VastClient
from summon.providers.vast.models import Offer
from summon.providers.vast.query import OfferQuery
from summon.ui import model_picker, pause, tables
from summon.ui.live import live as live_view
from summon.ui.progress import ProgressView
from summon.ui.prompts import Aborted, Prompter

MAX_ATTEMPTS = 3
SEARCH_LIMIT = 40  # offers fetched by price, then ranked by time to ready
SHOWN_OFFERS = 10
_CANCEL = -1


class NoOffersError(SummonError):
    """No offer matches the plan (the wizard may then offer more GPUs)."""


@dataclass
class DeployOptions:
    model: str | None = None
    engine: str | None = None
    context: int | None = None
    num_gpus: int = 1
    gpu_names: list[str] = field(default_factory=list)
    countries: list[str] = field(default_factory=list)
    max_price: float | None = None
    offer_id: int | None = None
    variant: str | None = None  # GGUF quantization, e.g. Q4_K_M
    interruptible: bool = False  # bid price: cheaper, but can be outbid and stopped
    race: int | None = None  # hosts to rent and race; None = `deploy.race_hosts`
    yes: bool = False  # no prompts: cheapest offer, auto-retry, keep defaults
    keep: bool = False  # leave the instance running at the end


@dataclass
class Plan:
    details: ModelDetails
    engine: Engine
    context: int
    vram_per_gpu: float
    disk_gib: float
    num_gpus: int
    variant: GgufVariant | None = None  # the GGUF file(s), for llama.cpp/Ollama

    @property
    def served_name(self) -> str:
        return self.engine.served_name(
            self.details.repo_id, self.variant.label if self.variant else None
        )

    @property
    def download_bytes(self) -> int | None:
        return self.variant.size_bytes if self.variant else self.details.weights_bytes

    @property
    def image_bytes(self) -> float:
        return self.engine.image_pull_gb * 1e9

    @property
    def model_label(self) -> str:
        suffix = f" {self.variant.label}" if self.variant else ""
        return f"{self.details.repo_id}{suffix}"


InspectFn = Callable[[str], ModelDetails]


# --------------------------------------------------------------------------- steps 1-3


def load_model(repo_id: str, inspect: InspectFn = inspect_model) -> ModelDetails:
    """Non-interactive model step (``--model``): same checks as the picker."""
    details = inspect(repo_id)
    if details.unsupported:
        raise SummonError(f"{repo_id} cannot be served", hint=details.unsupported)
    if details.access is Access.NEEDS_TOKEN:
        raise SummonError(
            f"{repo_id} is gated", hint="Add a Hugging Face token with `summon init`."
        )
    if details.access is Access.NEEDS_ACCEPTANCE:
        raise SummonError(
            f"{repo_id} is gated and your account has not been granted access",
            hint=f"Accept the licence at {hub_client.repo_url(repo_id)}",
        )
    return details


def select_variant(
    prompter: Prompter, details: ModelDetails, opts: DeployOptions
) -> GgufVariant | None:
    """The GGUF file to serve: ``--variant``, else the Q4_K_M-ish default (``--yes``), else ask."""
    if details.fmt != "gguf":
        if opts.variant:
            raise SummonError("--variant only applies to GGUF repos")
        return None
    if not details.gguf_variants:
        raise SummonError(f"No usable GGUF files in {details.repo_id}")
    if opts.variant:
        return details.variant(opts.variant)
    if opts.yes:
        default = details.default_variant()
        assert default is not None
        return default
    return model_picker.choose_variant(prompter, details)


ExistsFn = Callable[[str], bool]


def find_instruct_version(repo_id: str, exists: ExistsFn) -> str | None:
    """The chat-tuned sibling of a base model, if one of the usual names exists."""
    for candidate in instruct_candidates(repo_id)[:4]:
        if exists(candidate):
            return candidate
    return None


def check_chat_support(
    console: Console,
    prompter: Prompter,
    details: ModelDetails,
    variant: GgufVariant | None,
    opts: DeployOptions,
    inspect: InspectFn = inspect_model,
    exists: ExistsFn | None = None,
) -> tuple[ModelDetails, GgufVariant | None]:
    """Before anything is rented: will this model work as a chatbot? Base models are
    flagged, and the instruct version is offered when there is one."""
    if details.chat_template is not False and not details.looks_base:
        return details, variant
    with console.status("Looking for a chat-tuned version..."):
        instruct = find_instruct_version(details.repo_id, exists or hub_client.repo_exists)
    if details.chat_template is False:
        console.print(
            f"[yellow]No chat template:[/] {details.repo_id} looks like a base model (trained to "
            "continue text, not to chat). summon will chat with it in transcript mode: the "
            "conversation is sent as a script and the model writes the assistant's lines. "
            "That works, best on 7B+ models, but an instruct version chats much better."
        )
    else:
        console.print(
            f"[yellow]Possibly a base model:[/] {details.repo_id} has a chat template, but "
            "nothing in its name or tags says it was chat-tuned. If replies ramble or run on, "
            "try /mode transcript in the chat."
        )
    if instruct is None:
        return details, variant
    if opts.yes:
        console.print(f"Instruct version: [bold]{instruct}[/] (deploy it with -m {instruct})")
        return details, variant
    choice = prompter.select(
        "Which model?",
        [
            (f"{instruct}  (instruct version, recommended for chat)", "instruct"),
            (f"{details.repo_id}  (base model)", "base"),
        ],
        default="instruct",
    )
    if choice != "instruct":
        return details, variant
    with console.status(f"Inspecting {instruct}..."):
        new = load_model(instruct, inspect)
    new_variant = None
    if new.fmt == "gguf":
        if variant is not None:
            with contextlib.suppress(SummonError):
                new_variant = new.variant(variant.label)
        if new_variant is None:
            new_variant = select_variant(prompter, new, replace(opts, variant=None))
    suffix = f" {new_variant.label}" if new_variant else ""
    console.print(f"Model: [bold]{new.repo_id}[/]{suffix}")
    return new, new_variant


def _verdict(engine: Engine, details: ModelDetails, variant: GgufVariant | None) -> Compat:
    model = engine.compatibility(details)
    if not model.ok:
        return model
    file = registry.variant_compatibility(engine, variant)
    if not file.ok:
        return file
    return Compat(True, warning="; ".join(w for w in (model.warning, file.warning) if w))


def choose_engine(
    console: Console,
    prompter: Prompter,
    details: ModelDetails,
    opts: DeployOptions,
    variant: GgufVariant | None = None,
) -> Engine:
    """``--engine``, else ask (recommended first, `deploy.default_engine` preselected)."""
    if opts.engine:
        engine = registry.get(opts.engine)
        verdict = _verdict(engine, details, variant)
        if not verdict.ok:
            raise SummonError(f"{engine.label} cannot serve {details.repo_id}", hint=verdict.reason)
    else:
        verdicts = [(e, _verdict(e, details, variant)) for e, _ in registry.compatible(details)]
        usable = [(e, v) for e, v in verdicts if v.ok]
        if not usable:
            reasons = "; ".join(f"{e.label}: {v.reason}" for e, v in verdicts)
            raise SummonError(f"No available engine can serve {details.repo_id}", hint=reasons)
        recommended = usable[0][0]
        preferred = config.load().deploy.default_engine
        default = next((e.name for e, _ in usable if e.name == preferred), recommended.name)
        if len(usable) == 1 or opts.yes:
            name = default
        else:
            for e, v in verdicts:
                if not v.ok:
                    console.print(f"[dim]{e.label}: not available - {v.reason}[/]")
            choices = [
                (
                    f"{e.label:<10} {e.summary}" + ("  (recommended)" if e is recommended else ""),
                    e.name,
                )
                for e, _ in usable
            ]
            name = prompter.select("Engine:", choices, default=default)
        engine, verdict = next((e, v) for e, v in usable if e.name == name)
    console.print(f"Engine: [bold]{engine.label}[/] ({engine.image})")
    if not engine.api_key:
        console.print(
            f"[dim]{engine.label} has no API key; it is reachable only through your SSH tunnel.[/]"
        )
    if verdict.warning:
        console.print(f"[yellow]Note:[/] {verdict.warning}")
    return engine


def choose_context(prompter: Prompter, details: ModelDetails, opts: DeployOptions) -> int:
    model_max = details.max_context
    if opts.context:
        if model_max and opts.context > model_max:
            raise SummonError(f"--context {opts.context} exceeds the model's maximum {model_max}")
        return opts.context
    ctx = sizing.default_context(model_max)
    if opts.yes:
        return ctx
    while True:
        limit = f", max {model_max}" if model_max else ""
        raw = prompter.text(f"Context length in tokens (prompt + reply{limit}):", default=str(ctx))
        raw = raw.strip().lower().replace("k", "000")
        if raw.isdigit() and 512 <= int(raw) <= (model_max or 1 << 20):
            return int(raw)


def make_plan(
    details: ModelDetails,
    engine: Engine,
    context: int,
    num_gpus: int,
    variant: GgufVariant | None = None,
) -> Plan:
    weights = variant.size_bytes if variant else details.weights_bytes
    if not weights:
        raise SummonError(f"Could not determine the weight size of {details.repo_id}")
    est = sizing.estimate(weights, context=context, arch=details.arch, params=details.params)
    return Plan(
        details=details,
        engine=engine,
        context=context,
        vram_per_gpu=sizing.per_gpu_vram_gib(est, num_gpus),
        disk_gib=float(math.ceil(sizing.disk_gib(weights, image_gib=engine.image_gib))),
        num_gpus=num_gpus,
        variant=variant,
    )


# --------------------------------------------------------------------------- step 4: GPU


def offer_query(plan: Plan, opts: DeployOptions, max_dph: float, exclude: list[int]) -> OfferQuery:
    return OfferQuery(
        min_vram_gib=plan.vram_per_gpu,
        num_gpus=plan.num_gpus,
        disk_gib=plan.disk_gib,
        max_dph=max_dph,
        min_cuda=plan.engine.min_cuda,
        min_compute_cap=registry.min_compute_cap(plan.engine, plan.details),
        gpu_names=opts.gpu_names,
        countries=opts.countries,
        exclude_countries=config.load().deploy.exclude_countries,
        exclude_machine_ids=exclude,
        interruptible=opts.interruptible,
        limit=SEARCH_LIMIT,
    )


def estimates(
    plan: Plan, offers: list[Offer], opts: DeployOptions
) -> dict[int, readiness.Estimate]:
    return {
        o.id: readiness.estimate(o, price(o, opts), plan.image_bytes, plan.download_bytes)
        for o in offers
    }


def rank_offers(
    plan: Plan, offers: list[Offer], opts: DeployOptions
) -> tuple[list[Offer], dict[int, readiness.Estimate], int]:
    """Cheapest *start* first (setup time is billed), slow hosts for this model dropped.
    Returns ``(the best SHOWN_OFFERS, their estimates, how many were dropped as too slow)``."""
    est = estimates(plan, offers, opts)
    max_dl = config.load().deploy.max_download_minutes * 60 or None
    ranked, dropped = readiness.rank(offers, est, max_dl)
    return ranked[:SHOWN_OFFERS], est, dropped


def choose_offer(
    console: Console,
    prompter: Prompter,
    client: VastClient,
    plan: Plan,
    opts: DeployOptions,
    max_dph: float,
    exclude: list[int],
) -> Offer:
    if opts.offer_id is not None and not exclude:
        offer = client.get_offer(opts.offer_id, plan.disk_gib, opts.interruptible)
        if offer is None:
            raise SummonError(f"Offer {opts.offer_id} is no longer available", hint="Search again.")
        if offer.vram_gib < plan.vram_per_gpu * 0.99:
            console.print(
                f"[yellow]Warning:[/] {offer.vram_gib:.0f} GB is less than the "
                f"{plan.vram_per_gpu:.1f} GB this model needs at this context."
            )
        if price(offer, opts) > max_dph:
            raise SummonError(
                f"Offer costs ${price(offer, opts):.3f}/hr, above your ${max_dph:.2f}/hr limit",
                hint="Pass --max-price or raise `budget.max_dph` with `summon config set`.",
            )
        return offer

    with console.status("Searching Vast.ai..."):
        offers = client.search_offers(offer_query(plan, opts, max_dph, exclude))
    if not offers:
        machines = f"{plan.num_gpus}-GPU machines" if plan.num_gpus > 1 else "GPU offers"
        raise NoOffersError(
            f"No {machines} with >= {plan.vram_per_gpu:.1f} GB per GPU under ${max_dph:.2f}/hr",
            hint="Try a shorter --context, a quantized model, --max-price, or fewer filters.",
        )
    offers, est, dropped = rank_offers(plan, offers, opts)
    if opts.yes:
        return offers[0]
    console.print(
        tables.offers_table(
            offers,
            interruptible=opts.interruptible,
            download_bytes=plan.download_bytes,
            estimates=est,
            title=f"GPUs with >= {plan.vram_per_gpu:.1f} GB, {plan.disk_gib:.0f} GB disk",
        )
    )
    if dropped:
        limit = config.load().deploy.max_download_minutes
        console.print(
            f"[dim]Hid {dropped} cheaper host(s) whose network would take over {limit} min "
            "to download these weights (`deploy.max_download_minutes`).[/]"
        )
    choices = [
        (tables.offer_choice_label(o, opts.interruptible, est.get(o.id)), i)
        for i, o in enumerate(offers)
    ]
    choices.append(("Cancel", _CANCEL))
    index = prompter.select("Pick a GPU (cheapest to get chatting first):", choices, default=0)
    if index == _CANCEL:
        raise SummonError("Cancelled")
    return offers[index]


def race_size(opts: DeployOptions) -> int:
    """How many hosts to rent at once. An explicit --offer is a single, chosen machine."""
    if opts.offer_id is not None:
        return 1
    return opts.race if opts.race is not None else config.load().deploy.race_hosts


def race_cost(plan: Plan, offer: Offer, opts: DeployOptions) -> float:
    """Rough cost of each extra host: billed until the first host is up, plus its image
    download fee. Estimated from the chosen offer."""
    hours = readiness.start_seconds(offer, plan.image_bytes) / 3600
    return price(offer, opts) * hours + offer.download_cost(int(plan.image_bytes))


def pick_spares(
    console: Console,
    client: VastClient,
    plan: Plan,
    opts: DeployOptions,
    max_dph: float,
    offer: Offer,
    excluded: list[int],
) -> list[Offer]:
    """The next-best offers on other machines, to race against ``offer``."""
    n = race_size(opts) - 1
    if n <= 0:
        return []
    skip = {*excluded, offer.machine_id}
    try:
        found = client.search_offers(offer_query(plan, opts, max_dph, [m for m in skip if m]))
    except SummonError:
        return []  # no race, just the chosen host
    ranked, _, _ = rank_offers(plan, found, opts)
    spares = [o for o in ranked if o.id != offer.id and o.machine_id not in skip][:n]
    if spares:
        names = ", ".join(f"{o.gpu_label} (${price(o, opts):.3f}/hr)" for o in spares)
        console.print(f"[dim]Racing against: {names}. The first host up is kept.[/]")
    return spares


def price(offer: Offer, opts: DeployOptions) -> float:
    """$/hr for this rental, storage included."""
    return offer.bid_dph_total() if opts.interruptible else offer.dph_total


def choose_gpus_and_offer(
    console: Console,
    prompter: Prompter,
    client: VastClient,
    plan: Plan,
    opts: DeployOptions,
    max_dph: float,
) -> tuple[Plan, Offer]:
    """The GPU step. When no single GPU fits, offer to split the model across several."""
    try:
        return plan, choose_offer(console, prompter, client, plan, opts, max_dph, [])
    except NoOffersError as exc:
        counts = registry.gpu_counts(plan.engine, plan.details)
        if plan.num_gpus > 1 or opts.offer_id is not None or not counts:
            raise
        options = {
            n: make_plan(plan.details, plan.engine, plan.context, n, plan.variant) for n in counts
        }
        if opts.yes:  # renting several GPUs is the user's call, not a silent fallback
            n = counts[0]
            raise SummonError(
                exc.message,
                hint=f"Split it across GPUs with --gpus {n} "
                f"(>= {options[n].vram_per_gpu:.1f} GB each), or: {exc.hint}",
            ) from exc
        console.print(f"[yellow]{exc.message}.[/]")
        choices = [
            (f"{n} GPUs with >= {p.vram_per_gpu:.1f} GB each", n) for n, p in options.items()
        ]
        n = prompter.select(
            "Split the model across several GPUs?",
            [*choices, ("Cancel", _CANCEL)],
            default=counts[0],
        )
        if n == _CANCEL:
            raise SummonError("Cancelled") from exc
        plan = options[n]
        console.print(
            f"Needs {n} GPUs with >= [bold]{plan.vram_per_gpu:.1f} GB[/] each "
            f"({plan.engine.label} splits the model between them)."
        )
        return plan, choose_offer(console, prompter, client, plan, opts, max_dph, [])


def confirm_cost(
    console: Console,
    prompter: Prompter,
    client: VastClient,
    plan: Plan,
    offer: Offer,
    opts: DeployOptions,
) -> bool:
    settings = config.load()
    credit = client.current_user().available_credit
    dph = price(offer, opts)
    hours = f"  (≈ {credit / dph:.0f} h of credit)" if credit and dph else ""
    each = " each" if offer.num_gpus > 1 else ""
    kind = " · [yellow]interruptible[/]" if opts.interruptible else ""
    dl_cost = offer.download_cost(plan.download_bytes)
    ready = readiness.estimate(offer, dph, plan.image_bytes, plan.download_bytes)
    dl_line = (
        f"Downloading the weights ({(plan.download_bytes or 0) / 1e9:.1f} GB) costs "
        f"~${dl_cost:.2f} on this host (${offer.inet_down_cost or 0:.3f}/GB)\n"
        if dl_cost >= 0.01
        else ""
    )
    console.print(
        Panel(
            Text.from_markup(
                f"[bold]{plan.model_label}[/] · {plan.engine.label} · "
                f"{plan.context // 1024}k context\n"
                f"[bold]{offer.gpu_label}[/] {offer.vram_gib:.0f} GB{each} in "
                f"{offer.country or '?'} · disk {plan.disk_gib:.0f} GB\n"
                f"{dl_line}"
                f"Ready in ~{readiness.human_duration(ready.setup_s)} "
                "[dim](estimate from the host's download speed)[/]\n"
                f"[bold]${dph:.3f}/hr[/]{kind} · balance "
                f"{f'${credit:.2f}' if credit is not None else '?'}{hours}\n"
                "[dim]First start downloads the engine image and the weights; "
                "you pay from the moment the GPU is rented.[/]"
            ),
            title="Confirm",
            expand=False,
        )
    )
    if credit is not None and dph * settings.budget.min_hours > credit:
        raise SummonError(
            f"Balance ${credit:.2f} would last under {settings.budget.min_hours * 60:.0f} minutes "
            f"at ${dph:.3f}/hr",
            hint="Add credit at https://cloud.vast.ai/billing/ or lower `budget.min_hours`.",
        )
    race = race_size(opts)
    if race > 1:
        console.print(
            f"[dim]Race: summon also rents the next {race - 1} best host(s), keeps the first "
            f"one to start and destroys the others (~${race_cost(plan, offer, opts):.2f} each).[/]"
        )
    if opts.interruptible:
        console.print(
            f"[yellow]Interruptible:[/] summon bids ${offer.bid_price():.3f}/hr. If someone bids "
            "more, the instance stops mid-chat; its disk keeps billing until you destroy it."
        )
    orphan = settings.deploy.orphan_timeout_minutes
    if orphan:
        console.print(
            f"[dim]Safety net: the instance destroys itself after {orphan} min without contact "
            "from summon (`deploy.orphan_timeout_minutes`).[/]"
        )
    if credit is not None and credit < settings.budget.min_balance:
        console.print(
            f"[yellow]Low balance:[/] ${credit:.2f} is under your "
            f"${settings.budget.min_balance:.2f} warning level."
        )
    if opts.yes:
        return True
    return prompter.confirm("Start billing and deploy?", default=False)


# --------------------------------------------------------------------------- deploy


def destroy_deployment(
    client: VastClient, dep: db.Deployment, *, failed: str | None = None
) -> bool:
    """Destroy the instance this deployment created (if any) and record it with its cost."""
    cost = dep.cost_usd
    gone = False
    if dep.instance_id is not None:
        inst = client.get_instance(dep.instance_id)
        if inst is not None:
            # retries and pause/resume stretches add up on one deployment
            cost = (cost or 0.0) + billing.current_stretch_cost(dep, inst)
        else:
            cost = (cost or 0.0) + vanished_cost(dep)
        gone = client.destroy_instance(dep.instance_id)
    db.update(
        dep,
        status=db.FAILED if failed else db.DESTROYED,
        error=failed,
        destroyed_at=db.now(),
        cost_usd=cost,
    )
    secrets.delete_deployment_key(dep.name)
    return gone


def vanished_cost(dep: db.Deployment) -> float:
    """Cost estimate for an instance that is already gone (e.g. the safety net destroyed it):
    $/hr from creation until the last contact plus the orphan timeout, capped at now."""
    if dep.status == db.PAUSED:
        return billing.current_stretch_cost(dep, None)  # stopped: disk only, no watchdog
    if not dep.dph:
        return 0.0
    start = datetime.fromisoformat(dep.running_since or dep.created_at)
    last = datetime.fromisoformat(dep.last_activity_at or dep.ready_at or dep.created_at)
    end = min(
        datetime.now(tz=UTC),
        last + timedelta(minutes=config.load().deploy.orphan_timeout_minutes + 1),
    )
    return max(0.0, (end - start).total_seconds() / 3600 * dep.dph)


def adopt_by_label(client: VastClient, dep: db.Deployment) -> None:
    """Find an instance created for ``dep`` whose id we never received (interrupted create)."""
    try:
        matches = [i for i in client.list_instances(dep.label) if i.label == dep.label]
    except SummonError:
        return
    if matches:
        db.update(dep, instance_id=matches[0].id)


def _show_failure(console: Console, exc: DeployError) -> None:
    console.print(
        f"[red]Deploy failed while '{exc.phase.value.replace('_', ' ')}':[/] {exc.message}"
    )
    if exc.hint:
        console.print(f"[dim]{exc.hint}[/]")
    if exc.log_tail:
        tail = "\n".join(exc.log_tail.splitlines()[-40:])
        console.print(Panel(Text(tail), title="Engine log (last lines)", border_style="red"))


def _after_failure(
    console: Console, prompter: Prompter, exc: DeployError, attempt: int, opts: DeployOptions
) -> str:
    """'retry', 'stop' or 'keep'."""
    can_retry = exc.host_problem and attempt < MAX_ATTEMPTS
    if opts.yes:
        return "retry" if can_retry else "stop"
    choices = []
    if can_retry:
        choices.append(("Destroy it and try another machine", "retry"))
    if exc.resumable:
        choices.append(("Keep waiting on this machine (still billing)", "wait"))
    choices += [
        ("Destroy it and stop", "stop"),
        ("Keep it running to investigate (still billing)", "keep"),
    ]
    return prompter.select("What now?", choices, default=choices[0][1])


def deploy(
    console: Console,
    prompter: Prompter,
    client: VastClient,
    plan: Plan,
    offer: Offer,
    opts: DeployOptions,
    max_dph: float,
    *,
    orchestrator_factory: Callable[..., Orchestrator] = Orchestrator,
) -> Running | None:
    """Create the deployment and run it to READY, retrying host failures on other machines."""
    settings = config.load()
    name = new_name(plan.details.repo_id)
    api_key = new_api_key()
    dep = db.insert(
        db.Deployment(
            name=name,
            model_id=plan.details.repo_id,
            model_file=plan.variant.files[0] if plan.variant else None,
            engine=plan.engine.name,
            served_name=plan.served_name,
            context=plan.context,
            num_gpus=plan.num_gpus,
            remote_port=plan.engine.port,
            status=Phase.CREATING.value,
            created_at=db.now(),
            interruptible=opts.interruptible,
            chat_mode=plan.details.chat_mode,
        )
    )
    secrets.put_deployment_key(name, api_key)
    spec = DeploySpec(
        repo_id=plan.details.repo_id,
        served_name=plan.served_name,
        model_file=plan.variant.files[0] if plan.variant else None,
        context=plan.context,
        num_gpus=plan.num_gpus,
        api_key=api_key,
        # The host can read anything we send, so the token only goes along when needed.
        hf_token=hub_client.token() if plan.details.gated else None,
        orphan_minutes=settings.deploy.orphan_timeout_minutes,
        download_bytes=plan.download_bytes,
        skip_patterns=tuple(plan.details.skip_patterns),
    )
    if spec.hf_token:
        console.print("[dim]Gated model: your HF token is sent to the instance to download it.[/]")
    try:
        return _deploy_attempts(
            console, prompter, client, plan, offer, opts, max_dph, dep, spec, api_key,
            orchestrator_factory,
        )  # fmt: skip
    finally:
        _settle(dep)


def _settle(dep: db.Deployment) -> None:
    """A deploy that ends with no instance must not stay "creating" forever (e.g. Ctrl+C or
    a closed terminal at the "pick another GPU" prompt after a failed attempt)."""
    fresh = db.get(dep.name)
    if fresh is not None and fresh.is_active and fresh.instance_id is None:
        db.update(fresh, status=db.FAILED, error=fresh.error or "ended with no instance running")


def _deploy_attempts(
    console: Console,
    prompter: Prompter,
    client: VastClient,
    plan: Plan,
    offer: Offer,
    opts: DeployOptions,
    max_dph: float,
    dep: db.Deployment,
    spec: DeploySpec,
    api_key: str,
    orchestrator_factory: Callable[..., Orchestrator],
) -> Running | None:
    settings = config.load()
    name = dep.name
    excluded: list[int] = []
    attempt = 0
    resume = False
    view = ProgressView()
    orch: Orchestrator | None = None
    while True:
        if not resume:
            attempt += 1
            view = ProgressView()
            orch = orchestrator_factory(
                client,
                plan.engine,
                key_path=settings.ssh.key_path,
                progress=view.update,
                warn=lambda message: console.print(f"[yellow]{message}[/]"),
                interruptible=opts.interruptible,
                timeouts=Timeouts.from_settings(
                    settings.deploy.download_stall_minutes, settings.deploy.max_download_minutes
                ),
            )
            console.print(f"\nDeploying [bold]{name}[/] on {offer.gpu_label} (offer {offer.id})")
        assert orch is not None
        try:
            with live_view(view, console):
                if resume:
                    resume = False
                    return orch.resume(dep, spec)
                spares = pick_spares(console, client, plan, opts, max_dph, offer, excluded)
                return orch.run(dep, spec, offer, plan.disk_gib, spares)
        except OfferUnavailableError:
            console.print("[yellow]That offer was just taken.[/] Picking the next one.")
            db.update(dep, status=Phase.CREATING.value, instance_id=None)
            if offer.machine_id:
                excluded.append(offer.machine_id)
            offer = choose_offer(console, prompter, client, plan, opts, max_dph, excluded)
            continue
        except DeployError as exc:
            _show_failure(console, exc)
            action = _after_failure(console, prompter, exc, attempt, opts)
            if action == "wait":
                console.print("[dim]Waiting on the same machine (still billing).[/]")
                resume = True
                continue
            if action == "keep":
                db.update(dep, error=exc.message)
                console.print(
                    f"[yellow]Instance {dep.instance_id} is still billing.[/] "
                    f"Look around: summon logs {name}   Destroy: summon destroy {name}"
                )
                return None
            destroy_deployment(client, dep, failed=exc.message)
            console.print(f"[green]Destroyed instance {dep.instance_id}.[/]")
            if action == "stop":
                return None
            if dep.machine_id:
                excluded.append(dep.machine_id)
            db.update(
                dep, status=Phase.CREATING.value, instance_id=None, error=None, destroyed_at=None
            )
            secrets.put_deployment_key(name, api_key)
            offer = choose_offer(console, prompter, client, plan, opts, max_dph, excluded)
            if not opts.yes and not prompter.confirm(
                f"Try {offer.gpu_label} for ${price(offer, opts):.3f}/hr?", default=True
            ):
                db.update(dep, status=db.FAILED, destroyed_at=db.now())
                return None
        except KeyboardInterrupt:
            console.print("\n[yellow]Interrupted.[/]")
            if dep.instance_id is None:
                adopt_by_label(client, dep)  # Ctrl+C may land while Vast is creating it
            if dep.instance_id is None:
                db.update(dep, status=db.FAILED, error="interrupted")
                return None
            if opts.yes or prompter.confirm(
                f"Destroy instance {dep.instance_id} now to stop billing?", default=True
            ):
                destroy_deployment(client, dep, failed="interrupted")
                console.print(f"[green]Destroyed instance {dep.instance_id}.[/]")
            else:
                console.print(f"[yellow]Still billing.[/] Destroy later: summon destroy {name}")
            return None


# --------------------------------------------------------------------------- ready


def endpoint_panel(base_url: str, api_key: str, served_name: str) -> Panel:
    curl = "curl.exe" if sys.platform == "win32" else "curl"
    return Panel(
        Text.from_markup(
            f"Base URL : [bold]{base_url}/v1[/]\n"
            f"API key  : {api_key}\n"
            f"Model    : {served_name}\n\n"
            f'[dim]{curl} {base_url}/v1/models -H "Authorization: Bearer {api_key}"\n'
            f"OPENAI_BASE_URL={base_url}/v1  OPENAI_API_KEY={api_key}[/]"
        ),
        title="OpenAI-compatible endpoint (via SSH tunnel)",
        expand=False,
    )


def finish(
    console: Console,
    prompter: Prompter,
    client: VastClient,
    running: Running,
    opts: DeployOptions,
    *,
    smoke: bool = True,
    transport: httpx.BaseTransport | None = None,
) -> None:
    """READY: chat (interactive) or a quick test message (``--yes``), then the destroy question."""
    dep, tunnel = running.deployment, running.tunnel
    api_key = secrets.get_deployment_key(dep.name) or ""
    reason: str | None = None
    _check_watchdog(console, running)
    try:
        if opts.yes:
            if smoke:
                _smoke(
                    console, tunnel.base_url, api_key, dep.served_name, transport,
                    transcript=dep.chat_mode == "transcript",
                )  # fmt: skip
            console.print(endpoint_panel(tunnel.base_url, api_key, dep.served_name))
        else:
            from summon.chat.launch import run_chat  # the REPL pulls in prompt_toolkit

            inst = client.get_instance(dep.instance_id) if dep.instance_id is not None else None
            console.print(
                f"[dim]Endpoint for other tools: {tunnel.base_url}/v1 "
                f"(`summon tunnel {dep.name}` shows the key)[/]"
            )
            reason = run_chat(
                console, client, dep, tunnel, running.target, api_key,
                started_at=inst.start_date if inst else None,
            )  # fmt: skip
    except BaseException:
        still_billing_reminder(console, dep)
        raise
    finally:
        tunnel.close()
    if opts.yes and not opts.keep:
        destroy_deployment(client, dep)
        console.print(f"[green]Destroyed {dep.name}.[/] Billing stopped.")
        return
    end_of_session(console, client, dep, prompter, keep=opts.keep, reason=reason)


def _check_watchdog(console: Console, running: Running) -> None:
    if not config.load().deploy.orphan_timeout_minutes:
        return
    status = watchdog_status(running.target)
    if status.startswith("armed"):
        return
    reason = "Vast gave the instance no API key" if status == "no-key" else "it did not start"
    console.print(
        f"[yellow]Safety net inactive:[/] {reason}. If this computer loses contact, the "
        f"instance keeps billing until you run `summon destroy {running.deployment.name}`."
    )


def _smoke(
    console: Console,
    base_url: str,
    api_key: str,
    served_name: str,
    transport: httpx.BaseTransport | None,
    transcript: bool = False,
) -> None:
    with console.status("Sending a test message..."):
        try:
            with httpx.Client(timeout=120.0, transport=transport) as http:
                result = health.smoke_test(
                    http, base_url, api_key=api_key, served_name=served_name, transcript=transcript
                )
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            console.print(f"[yellow]Test message failed:[/] {exc}")
            return
    speed = f", {result.tokens_per_second:.0f} tok/s" if result.tokens_per_second else ""
    console.print(f"[green]Model says:[/] {result.reply}")
    console.print(f"[dim]({result.seconds:.1f} s{speed})[/]")


def still_billing_reminder(console: Console, dep: db.Deployment) -> None:
    """Printed whenever summon exits abnormally with an instance it started still running."""
    console.print(
        f"\n[yellow]{dep.name} is still running and billing (${dep.dph or 0:.3f}/hr).[/] "
        f"summon chat {dep.name} · summon destroy {dep.name}"
    )


def end_of_session(
    console: Console,
    client: VastClient,
    dep: db.Deployment,
    prompter: Prompter,
    *,
    keep: bool,
    reason: str | None,
) -> None:
    """After a chat: the idle timer destroys without asking; otherwise ask (or keep)."""
    if reason == "idle" and not keep:
        if config.load().deploy.idle_action == "pause" and pause.pausable(dep) is None:
            console.print("[dim]Idle timeout (`deploy.idle_timeout_minutes`): pausing.[/]")
            pause.pause_deployment(console, client, dep)
            return
        destroy_deployment(client, dep)
        console.print(
            f"[green]Destroyed {dep.name}[/] after the idle timeout "
            "(`deploy.idle_timeout_minutes`). Billing stopped."
        )
        return
    offer_destroy(console, client, dep, prompter, keep=keep)


def offer_destroy(
    console: Console, client: VastClient, dep: db.Deployment, prompter: Prompter, *, keep: bool
) -> None:
    """The end-of-session question; its default comes from ``deploy.destroy_on_exit``."""
    action = "keep"
    if not keep:
        settings = config.load()
        choices = [("Destroy it: billing stops", "destroy")]
        if pause.pausable(dep) is None:
            choices.append((f"Pause it: {pause.disk_note(dep)}; resume in about a minute", "pause"))
        choices.append((f"Keep it running (${dep.dph or 0:.3f}/hr)", "keep"))
        try:
            action = prompter.select(
                f"Done with {dep.name}?",
                choices,
                default="destroy" if settings.deploy.destroy_on_exit else "keep",
            )
        except (Aborted, KeyboardInterrupt):
            action = "keep"
    if action == "pause":
        pause.pause_deployment(console, client, dep)
        return
    if action == "keep":
        console.print(
            f"[yellow]{dep.name} keeps running and billing.[/] Chat again: summon chat {dep.name}"
            f"   Destroy: summon destroy {dep.name}"
        )
        return
    destroy_deployment(client, dep)
    console.print(f"[green]Destroyed {dep.name}.[/] Billing stopped.")


# --------------------------------------------------------------------------- entry point


def run_deploy(
    console: Console,
    prompter: Prompter,
    client: VastClient,
    opts: DeployOptions,
    *,
    inspect: InspectFn = inspect_model,
    orchestrator_factory: Callable[..., Orchestrator] = Orchestrator,
    smoke: bool = True,
    on_ready: Callable[[Running], None] | None = None,
) -> None:
    """The whole wizard. ``on_ready`` replaces the terminal ending (chat, then the destroy
    question): the full-screen app takes over the running deployment there."""
    settings = config.load()
    if settings.ssh.key_path is None:
        raise SummonError("No SSH key configured", hint="Run `summon init` first.")
    max_dph = opts.max_price if opts.max_price is not None else settings.budget.max_dph
    billing.running_banner(console, client)

    console.rule("Step 1/4  Model")
    if opts.model:
        with console.status(f"Inspecting {opts.model}..."):
            details = load_model(opts.model, inspect)
        variant = select_variant(prompter, details, opts)
        suffix = f" {variant.label}" if variant else ""
        console.print(f"Model: [bold]{details.repo_id}[/]{suffix}")
    else:
        selection = model_picker.pick_model(console, prompter, inspect=inspect)
        details, variant = selection.details, selection.variant
        if opts.variant and details.fmt == "gguf":
            variant = details.variant(opts.variant)

    details, variant = check_chat_support(console, prompter, details, variant, opts, inspect)

    console.rule("Step 2/4  Engine")
    engine = choose_engine(console, prompter, details, opts, variant)
    context = choose_context(prompter, details, opts)
    problem = registry.multi_gpu_problem(engine, details, opts.num_gpus)
    if problem:
        counts = registry.gpu_counts(engine, details)
        raise SummonError(
            f"{engine.label} cannot split {details.repo_id} across {opts.num_gpus} GPUs: {problem}",
            hint=f"Use --gpus {' or '.join(map(str, counts))}." if counts else None,
        )
    plan = make_plan(details, engine, context, opts.num_gpus, variant)
    console.print(
        f"Needs >= [bold]{plan.vram_per_gpu:.1f} GB[/] VRAM per GPU and "
        f"{plan.disk_gib:.0f} GB disk at {context:,} tokens of context."
    )

    console.rule("Step 3/4  GPU")
    plan, offer = choose_gpus_and_offer(console, prompter, client, plan, opts, max_dph)

    console.rule("Step 4/4  Confirm")
    if not confirm_cost(console, prompter, client, plan, offer, opts):
        console.print("Nothing rented.")
        return

    running = deploy(
        console, prompter, client, plan, offer, opts, max_dph,
        orchestrator_factory=orchestrator_factory,
    )  # fmt: skip
    if running is None:
        return
    if on_ready is not None:
        on_ready(running)
        return
    finish(console, prompter, client, running, opts, smoke=smoke)
