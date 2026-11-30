"""Start the REPL against a deployment whose tunnel is already open."""

import httpx2
from openai import OpenAI
from rich.console import Console

from summon.chat.render import MathMode
from summon.chat.repl import ChatApp, ChatContext
from summon.chat.session import ChatSession
from summon.core import config, db
from summon.deploy import remote
from summon.deploy.remote import SshTarget, Tunnel
from summon.engines import registry
from summon.engines.base import HEARTBEAT_COMMAND, LOG_FILE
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
        max_tokens=min(settings.chat.max_tokens, dep.context // 2),
        deployment_name=dep.name,
        mode="transcript" if dep.chat_mode == "transcript" else "chat",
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
    if load_id is not None:
        conv = session.load(load_id)
        console.print(f"[green]Continuing #{conv.id}[/] {conv.title or ''}")
        app.replay()
    try:
        app.run()
    finally:
        openai_client.close()
    return app.exit_reason
