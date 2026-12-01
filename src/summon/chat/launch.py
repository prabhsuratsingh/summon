"""Start the REPL against a deployment whose tunnel is already open."""

from dataclasses import dataclass

import httpx
import httpx2
from openai import OpenAI
from rich.console import Console

from summon.chat.render import MathMode
from summon.chat.repl import ChatApp, ChatContext
from summon.chat.session import ChatSession
from summon.core import config, db, secrets
from summon.core.errors import SummonError
from summon.deploy import health, remote
from summon.deploy.remote import SshTarget, Tunnel
from summon.engines import registry
from summon.engines.base import HEARTBEAT_COMMAND, LOG_FILE
from summon.hub import client as hub_client
from summon.hub import inspect as hub_inspect
from summon.providers.vast.client import VastClient


def run_chat(
    console: Console,
    client: VastClient,
    dep: db.Deployment,
    tunnel: Tunnel,
    target: SshTarget,
    api_key: str,
    *,
    started_at: float | None,
    math: MathMode | None = None,
    load_id: int | None = None,
) -> str | None:
    """Run the REPL. Returns why it ended: "idle" (idle timer) or None (the user left)."""
    app = build_chat(
        console, client, dep, tunnel, target, api_key, started_at=started_at, math=math
    )
    if load_id is not None:
        conv = app.session.load(load_id)
        console.print(f"[green]Continuing #{conv.id}[/] {conv.title or ''}")
        app.replay()
    try:
        app.run()
    finally:
        app.session.client.close()
    return app.exit_reason


def build_chat(
    console: Console,
    client: VastClient,
    dep: db.Deployment,
    tunnel: Tunnel,
    target: SshTarget,
    api_key: str,
    *,
    started_at: float | None,
    math: MathMode | None = None,
) -> ChatApp:
    """The chat session and its commands, wired to this deployment (REPL not started).
    The full-screen app drives the same object from its chat pane."""
    settings = config.load()
    engine = registry.get(dep.engine)
    openai_client = OpenAI(
        base_url=f"{tunnel.base_url}{engine.openai_base_path}",
        api_key=api_key,
        timeout=httpx2.Timeout(600.0, connect=10.0),  # the openai SDK uses httpx2
        max_retries=0,
    )
    session = ChatSession(
        client=openai_client,
        model=dep.served_name,
        context=dep.context,
        system_prompt=settings.chat.system_prompt,
        temperature=settings.chat.temperature,
        max_tokens=settings.chat.max_tokens,
        deployment_name=dep.name,
        mode="transcript" if dep.chat_mode == "transcript" else "chat",
        opens_think=hub_inspect.opens_think(
            hub_inspect.template_text(dep.model_id, hub_client.token())
        ),
    )

    def logs(lines: int) -> str:
        result = remote.run(target, f"tail -n {lines} {LOG_FILE} 2>&1", timeout=30)
        text = result.stdout if result.returncode == 0 else result.stderr
        return "\n".join(line.rsplit("\r", 1)[-1] for line in text.splitlines())

    def reconnect() -> None:
        tunnel.close()
        tunnel.open()

    def heartbeat() -> None:
        remote.run(target, HEARTBEAT_COMMAND, timeout=20)

    ctx = ChatContext(
        engine=engine.label,
        gpu=dep.gpu_name or "",
        dph=dep.dph,
        started_at=started_at,
        balance=lambda: client.current_user().available_credit,
        logs=logs,
        reconnect=reconnect,
        heartbeat=heartbeat if settings.deploy.orphan_timeout_minutes else None,
        idle_timeout_s=settings.deploy.idle_timeout_minutes * 60,
    )

    def touch() -> None:
        db.update(dep, last_activity_at=db.now())

    app = ChatApp(
        console,
        session,
        ctx,
        math=math or settings.chat.math,
        on_turn=touch,
    )
    app.mode_banner()
    return app


@dataclass
class Connection:
    """An open route to a ready deployment."""

    dep: db.Deployment
    target: SshTarget
    tunnel: Tunnel
    api_key: str
    started_at: float | None


def connect(client: VastClient, dep: db.Deployment) -> Connection:
    """Reach the instance, open the tunnel and wait until the model answers.
    The caller closes ``tunnel``."""
    from summon.commands.deploy import reach  # commands pull in typer

    api_key = secrets.get_deployment_key(dep.name)
    if not api_key:
        raise SummonError(f"No API key stored for {dep.name}")
    engine = registry.get(dep.engine)
    inst, target = reach(client, dep)
    tunnel = Tunnel(target, dep.remote_port, dep.local_port).open()
    try:
        with httpx.Client(timeout=10.0) as http:
            ready = health.wait_ready(
                http, tunnel.base_url, health_path=engine.health_path, api_key=api_key,
                served_name=dep.served_name,
            )  # fmt: skip
        if not ready:
            raise SummonError(f"{dep.name} is not answering", hint=f"Check: summon logs {dep.name}")
    except BaseException:
        tunnel.close()
        raise
    db.update(dep, local_port=tunnel.local_port)
    return Connection(dep, target, tunnel, api_key, inst.start_date)
