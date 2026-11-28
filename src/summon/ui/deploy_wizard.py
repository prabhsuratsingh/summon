"""``summon deploy``: model -> engine -> context -> GPU -> confirm -> deploy -> ready.

Paid steps are guarded: nothing is rented before the cost confirmation, a failed or
interrupted deploy asks before leaving an instance running, and only the instance this
deploy created is ever destroyed.
"""

import math
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

import httpx
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.text import Text

from summon import billing, sizing
from summon.core import config, db, secrets
from summon.core.errors import SummonError
from summon.deploy import health
from summon.deploy.orchestrator import (
    DeployError,
    Orchestrator,
    Running,
    new_api_key,
    new_name,
    watchdog_status,
)
from summon.engines import registry
from summon.engines.base import Compat, DeploySpec, Engine, Phase
from summon.hub import client as hub_client
from summon.hub.inspect import Access, GgufVariant, ModelDetails, inspect_model
from summon.providers.vast.client import OfferUnavailableError, VastClient
from summon.providers.vast.models import Offer
from summon.providers.vast.query import OfferQuery
from summon.ui import model_picker, tables
from summon.ui.progress import ProgressView
from summon.ui.prompts import Aborted, Prompter

MAX_ATTEMPTS = 3
_CANCEL = -1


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
        exclude_machine_ids=exclude,
        limit=10,
    )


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
        offer = client.get_offer(opts.offer_id, plan.disk_gib)
        if offer is None:
            raise SummonError(f"Offer {opts.offer_id} is no longer available", hint="Search again.")
        if offer.vram_gib < plan.vram_per_gpu * 0.99:
            console.print(
                f"[yellow]Warning:[/] {offer.vram_gib:.0f} GB is less than the "
                f"{plan.vram_per_gpu:.1f} GB this model needs at this context."
            )
        if offer.dph_total > max_dph:
            raise SummonError(
                f"Offer costs ${offer.dph_total:.3f}/hr, above your ${max_dph:.2f}/hr limit",
                hint="Pass --max-price or raise `budget.max_dph` with `summon config set`.",
            )
        return offer

    with console.status("Searching Vast.ai..."):
        offers = client.search_offers(offer_query(plan, opts, max_dph, exclude))
    if not offers:
        raise SummonError(
            f"No GPU offers with >= {plan.vram_per_gpu:.1f} GB under ${max_dph:.2f}/hr",
            hint="Try a shorter --context, a quantized model, --max-price, or fewer filters.",
        )
    if opts.yes:
        return offers[0]
    console.print(
        tables.offers_table(
            offers,
            title=f"GPUs with >= {plan.vram_per_gpu:.1f} GB, {plan.disk_gib:.0f} GB disk",
        )
    )
    choices = [(tables.offer_choice_label(o), i) for i, o in enumerate(offers)]
    choices.append(("Cancel", _CANCEL))
    index = prompter.select("Pick a GPU (cheapest first):", choices, default=0)
    if index == _CANCEL:
        raise SummonError("Cancelled")
    return offers[index]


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
    hours = (
        f"  (≈ {credit / offer.dph_total:.0f} h of credit)" if credit and offer.dph_total else ""
    )
    console.print(
        Panel(
            Text.from_markup(
                f"[bold]{plan.model_label}[/] · {plan.engine.label} · "
                f"{plan.context // 1024}k context\n"
                f"[bold]{offer.gpu_label}[/] {offer.vram_gib:.0f} GB in {offer.country or '?'} · "
                f"disk {plan.disk_gib:.0f} GB\n"
                f"[bold]${offer.dph_total:.3f}/hr[/] · balance "
                f"{f'${credit:.2f}' if credit is not None else '?'}{hours}\n"
                "[dim]First start downloads the engine image and the weights; "
                "you pay from the moment the GPU is rented.[/]"
            ),
            title="Confirm",
            expand=False,
        )
    )
    if credit is not None and offer.dph_total * settings.budget.min_hours > credit:
        raise SummonError(
            f"Balance ${credit:.2f} would last under {settings.budget.min_hours * 60:.0f} minutes "
            f"at ${offer.dph_total:.3f}/hr",
            hint="Add credit at https://cloud.vast.ai/billing/ or lower `budget.min_hours`.",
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
            cost = (cost or 0.0) + inst.cost_so_far  # retries add up on one deployment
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
    if not dep.dph:
        return 0.0
    start = datetime.fromisoformat(dep.created_at)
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
    )
    if spec.hf_token:
        console.print("[dim]Gated model: your HF token is sent to the instance to download it.[/]")

    excluded: list[int] = []
    attempt = 0
    while True:
        attempt += 1
        view = ProgressView()
        orch = orchestrator_factory(
            client, plan.engine, key_path=settings.ssh.key_path, progress=view.update
        )
        console.print(f"\nDeploying [bold]{name}[/] on {offer.gpu_label} (offer {offer.id})")
        try:
            with Live(view, console=console, refresh_per_second=4, transient=False):
                return orch.run(dep, spec, offer, plan.disk_gib)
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
                f"Try {offer.gpu_label} for ${offer.dph_total:.3f}/hr?", default=True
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
                _smoke(console, tunnel.base_url, api_key, dep.served_name, transport)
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
) -> None:
    with console.status("Sending a test message..."):
        try:
            with httpx.Client(timeout=120.0, transport=transport) as http:
                result = health.smoke_test(http, base_url, api_key=api_key, served_name=served_name)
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
    if not keep:
        settings = config.load()
        try:
            keep = not prompter.confirm(
                f"Destroy {dep.name} now? (${dep.dph or 0:.3f}/hr while it runs)",
                default=settings.deploy.destroy_on_exit,
            )
        except (Aborted, KeyboardInterrupt):
            keep = True
    if keep:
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
) -> None:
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

    console.rule("Step 2/4  Engine")
    engine = choose_engine(console, prompter, details, opts, variant)
    context = choose_context(prompter, details, opts)
    plan = make_plan(details, engine, context, opts.num_gpus, variant)
    console.print(
        f"Needs >= [bold]{plan.vram_per_gpu:.1f} GB[/] VRAM per GPU and "
        f"{plan.disk_gib:.0f} GB disk at {context:,} tokens of context."
    )

    console.rule("Step 3/4  GPU")
    offer = choose_offer(console, prompter, client, plan, opts, max_dph, [])

    console.rule("Step 4/4  Confirm")
    if not confirm_cost(console, prompter, client, plan, offer, opts):
        console.print("Nothing rented.")
        return

    running = deploy(
        console, prompter, client, plan, offer, opts, max_dph,
        orchestrator_factory=orchestrator_factory,
    )  # fmt: skip
    if running is not None:
        finish(console, prompter, client, running, opts, smoke=smoke)
