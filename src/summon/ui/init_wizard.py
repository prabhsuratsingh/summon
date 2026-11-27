"""``summon init``: collect, validate and store credentials.

Steps: Vast.ai API key -> Hugging Face token (optional) -> SSH key (registered on Vast).
``summon init --check`` re-validates what is stored without prompting.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from rich.console import Console
from rich.table import Table

from summon.core import config, paths, secrets, ssh
from summon.core.errors import AuthError, ServiceError, SshError, SummonError
from summon.core.secrets import Secret
from summon.hub import auth as hf_auth
from summon.providers.vast.client import KEYS_URL, VastClient
from summon.ui.prompts import Prompter

VastFactory = Callable[[str], VastClient]
HfWhoami = Callable[[str], hf_auth.HfIdentity]


@dataclass
class Deps:
    """External calls, injectable for tests."""

    vast: VastFactory = VastClient
    hf_whoami: HfWhoami = hf_auth.whoami
    ssh_dir: Path | None = None


@dataclass
class CheckResult:
    name: str
    ok: bool
    detail: str


# --------------------------------------------------------------------------- validation


def _describe_vast(deps: Deps, key: str) -> str:
    with deps.vast(key) as client:
        user = client.current_user()
    credit = user.available_credit
    parts = [user.display_name]
    if credit is not None:
        parts.append(f"credit ${credit:,.2f}")
    return ", ".join(parts)


def _describe_hf(deps: Deps, token: str) -> str:
    who = deps.hf_whoami(token)
    return f"{who.username} ({who.role} access)" if who.role else who.username


# --------------------------------------------------------------------------- credential steps


def _credential_step(
    console: Console,
    prompter: Prompter,
    secret: Secret,
    describe: Callable[[str], str],
    *,
    help_line: str,
    optional: bool = False,
) -> str | None:
    """Keep, replace or enter one secret. Returns the active value (or None if skipped)."""
    console.rule(f"[bold]{secret.label}")
    current = secrets.get(secret)
    origin = secrets.source(secret)

    if current and origin == "env":
        console.print(f"Using [cyan]{secret.env_var}[/] from the environment (not stored).")
        _report(console, describe, current)
        return current

    if current:
        try:
            detail = describe(current)
            console.print(f"Saved key [dim]{secrets.mask(current)}[/] is valid: {detail}")
            if prompter.confirm("Keep it?", default=True):
                return current
        except AuthError:
            console.print(f"[yellow]The saved key {secrets.mask(current)} is no longer valid.[/]")
        except ServiceError as exc:
            console.print(f"[yellow]Could not check the saved key:[/] {exc.message}")
            if prompter.confirm("Keep it anyway?", default=True):
                return current

    console.print(help_line)
    while True:
        value = prompter.secret(f"{secret.label}{' (Enter to skip)' if optional else ''}:").strip()
        if not value:
            if optional:
                console.print("[dim]Skipped. Gated models (Llama, Gemma...) will not download.[/]")
                return None
            console.print("[red]A value is required.[/]")
            continue
        try:
            detail = describe(value)
        except AuthError as exc:
            console.print(f"[red]{exc.message}.[/] {exc.hint or ''}")
            if not prompter.confirm("Try again?", default=True):
                return current
            continue
        except ServiceError as exc:
            console.print(f"[yellow]{exc.message}:[/] {exc.hint or ''}")
            if not prompter.confirm("Save it without checking?", default=False):
                continue
            detail = "not verified"
        where = secrets.put(secret, value)
        console.print(f"[green]Saved[/] to the {_store_name(where)}: {detail}")
        return value


def _report(console: Console, describe: Callable[[str], str], value: str) -> None:
    try:
        console.print(f"[green]Valid:[/] {describe(value)}")
    except SummonError as exc:
        console.print(f"[red]{exc.message}.[/] {exc.hint or ''}")


def _store_name(where: secrets.Source) -> str:
    return {"keyring": "OS keyring", "file": "local secrets file", "env": "environment"}[where]


# --------------------------------------------------------------------------- ssh step

_GENERATE = "__generate__"
_CUSTOM = "__custom__"


def _ssh_step(
    console: Console, prompter: Prompter, deps: Deps, vast_key: str | None
) -> Path | None:
    console.rule("[bold]SSH key")
    console.print(
        "summon reaches your GPU instance over SSH. The public key is uploaded to your "
        "Vast account; the private key never leaves this machine."
    )
    settings = config.file_settings()
    keys = ssh.find_keys(deps.ssh_dir)
    summon_key = paths.default_ssh_key()

    choices: list[tuple[str, str]] = []
    if not summon_key.exists():
        label = f"Generate a dedicated key for summon ({summon_key}) [recommended]"
        choices.append((label, _GENERATE))
    for k in keys:
        label = f"{k.private_path.name}  ({k.key_type}{', ' + k.comment if k.comment else ''})"
        choices.append((label, str(k.private_path)))
    choices.append(("Enter a path to another private key...", _CUSTOM))

    current = settings.ssh.key_path
    if current and any(v == str(current) for _, v in choices):
        default = str(current)
    elif summon_key.exists():
        default = str(summon_key)
    else:
        default = choices[0][1]

    pair: ssh.KeyPair | None = None
    while pair is None:
        picked = prompter.select("Which SSH key should summon use?", choices, default=default)
        try:
            if picked == _GENERATE:
                pair = ssh.generate_key(summon_key)
                console.print(f"[green]Generated[/] {pair.private_path}")
            elif picked == _CUSTOM:
                raw = prompter.text("Path to the private key:").strip().strip('"')
                pair = ssh.read_public_key(Path(raw).expanduser())
            else:
                pair = ssh.read_public_key(Path(picked))
        except SshError as exc:
            console.print(f"[red]{exc.message}.[/] {exc.hint or ''}")

    settings.ssh.key_path = pair.private_path
    config.save(settings)

    if vast_key is None:
        console.print("[yellow]No Vast API key, so the key was not uploaded to Vast.[/]")
        return pair.private_path
    try:
        with deps.vast(vast_key) as client:
            _, created = client.ensure_ssh_key(pair.public_key)
        if created:
            console.print("[green]Added[/] the public key to your Vast account.")
        else:
            console.print("This public key is already on your Vast account.")
    except SummonError as exc:
        console.print(f"[red]Could not upload the key to Vast:[/] {exc.message}. {exc.hint or ''}")
    return pair.private_path


# --------------------------------------------------------------------------- entry points


def run_init(console: Console, prompter: Prompter, deps: Deps | None = None) -> list[CheckResult]:
    deps = deps or Deps()
    console.print("[bold]summon setup[/]  Credentials are stored in your OS keyring.\n")

    vast_key = _credential_step(
        console,
        prompter,
        Secret.VAST_API_KEY,
        lambda k: _describe_vast(deps, k),
        help_line=f"Create an API key at [link={KEYS_URL}]{KEYS_URL}[/link]",
    )
    _credential_step(
        console,
        prompter,
        Secret.HF_TOKEN,
        lambda t: _describe_hf(deps, t),
        help_line=(
            f"Create a token with 'read' access at "
            f"[link={hf_auth.TOKENS_URL}]{hf_auth.TOKENS_URL}[/link]. "
            "Needed for gated models; optional otherwise."
        ),
        optional=True,
    )
    _ssh_step(console, prompter, deps, vast_key)

    console.print()
    results = run_check(deps)
    print_check(console, results)
    return results


def run_check(deps: Deps | None = None) -> list[CheckResult]:
    """Validate stored credentials without prompting."""
    deps = deps or Deps()
    results: list[CheckResult] = []

    vast_key = secrets.get(Secret.VAST_API_KEY)
    results.append(_check_secret(Secret.VAST_API_KEY, vast_key, lambda k: _describe_vast(deps, k)))
    hf_token = secrets.get(Secret.HF_TOKEN)
    if hf_token:
        results.append(_check_secret(Secret.HF_TOKEN, hf_token, lambda t: _describe_hf(deps, t)))
    else:
        results.append(CheckResult(Secret.HF_TOKEN.label, True, "not set (optional)"))

    key_path = config.load().ssh.key_path
    if key_path is None:
        results.append(CheckResult("SSH key", False, "not configured"))
    else:
        try:
            pair = ssh.read_public_key(key_path)
            detail = f"{pair.private_path} ({pair.key_type})"
            if vast_key:
                detail += _vast_key_status(deps, vast_key, pair.public_key)
            results.append(CheckResult("SSH key", True, detail))
        except SshError as exc:
            results.append(CheckResult("SSH key", False, exc.message))
    return results


def _vast_key_status(deps: Deps, vast_key: str, public_key: str) -> str:
    try:
        with deps.vast(vast_key) as client:
            registered = {ssh.normalize(k.text) for k in client.list_ssh_keys()}
    except SummonError:
        return ""
    return ", on Vast" if ssh.normalize(public_key) in registered else ", NOT on Vast"


def _check_secret(secret: Secret, value: str | None, describe: Callable[[str], str]) -> CheckResult:
    if not value:
        return CheckResult(secret.label, False, "not set")
    origin = secrets.source(secret)
    try:
        return CheckResult(secret.label, True, f"{describe(value)} [{origin}]")
    except SummonError as exc:
        return CheckResult(secret.label, False, exc.message)


def print_check(console: Console, results: list[CheckResult]) -> None:
    table = Table(title="Credentials", show_header=True, header_style="bold")
    table.add_column("Item")
    table.add_column("Status")
    table.add_column("Detail")
    for r in results:
        if r.ok and "NOT on Vast" in r.detail:
            status = "[yellow]warn[/]"
        else:
            status = "[green]ok[/]" if r.ok else "[red]missing/invalid[/]"
        table.add_row(r.name, status, r.detail)
    console.print(table)
    if not all(r.ok for r in results):
        console.print("Run [cyan]summon init[/] to fix.")
