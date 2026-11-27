"""Saved conversations: every message is written as soon as it exists (crash-safe).

Conversations belong to a model id, not an instance, so a chat can be continued on a
new deployment of the same model (``/load`` or ``summon chat --load``).
"""

import json
from dataclasses import dataclass
from typing import Any

from summon.core import db


@dataclass(frozen=True)
class Conversation:
    id: int
    deployment_name: str | None
    model_id: str
    title: str | None
    system_prompt: str | None
    created_at: str
    updated_at: str
    message_count: int = 0


@dataclass(frozen=True)
class Message:
    role: str
    content: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    created_at: str | None = None


def create(model_id: str, deployment_name: str | None, system_prompt: str | None) -> int:
    stamp = db.now()
    with db.connect() as conn:
        cur = conn.execute(
            "INSERT INTO conversations (deployment_name, model_id, system_prompt, created_at, "
            "updated_at) VALUES (?, ?, ?, ?, ?)",
            (deployment_name, model_id, system_prompt, stamp, stamp),
        )
        assert cur.lastrowid is not None
        return cur.lastrowid


def add_message(conversation_id: int, message: Message) -> None:
    stamp = db.now()
    with db.connect() as conn:
        conn.execute(
            "INSERT INTO messages (conversation_id, role, content, prompt_tokens, "
            "completion_tokens, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (
                conversation_id,
                message.role,
                message.content,
                message.prompt_tokens,
                message.completion_tokens,
                stamp,
            ),
        )
        conn.execute(
            "UPDATE conversations SET updated_at = ?, "
            "title = COALESCE(title, CASE WHEN ? = 'user' THEN ? END) WHERE id = ?",
            (stamp, message.role, _title(message.content), conversation_id),
        )


def set_title(conversation_id: int, title: str) -> None:
    with db.connect() as conn:
        conn.execute("UPDATE conversations SET title = ? WHERE id = ?", (title, conversation_id))


def set_system_prompt(conversation_id: int, prompt: str | None) -> None:
    with db.connect() as conn:
        conn.execute(
            "UPDATE conversations SET system_prompt = ? WHERE id = ?", (prompt, conversation_id)
        )


def get(conversation_id: int) -> Conversation | None:
    rows = _query("WHERE c.id = ?", (conversation_id,), limit=1)
    return rows[0] if rows else None


def list_recent(limit: int = 20, model_id: str | None = None) -> list[Conversation]:
    if model_id:
        return _query("WHERE c.model_id = ?", (model_id,), limit=limit)
    return _query("", (), limit=limit)


def messages(conversation_id: int) -> list[Message]:
    with db.connect() as conn:
        rows = conn.execute(
            "SELECT role, content, prompt_tokens, completion_tokens, created_at FROM messages "
            "WHERE conversation_id = ? ORDER BY id",
            (conversation_id,),
        ).fetchall()
    return [Message(*tuple(r)) for r in rows]


def delete(conversation_id: int) -> bool:
    with db.connect() as conn:
        cur = conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
        return cur.rowcount > 0


def export(conversation_id: int, fmt: str) -> str:
    conv = get(conversation_id)
    if conv is None:
        raise KeyError(conversation_id)
    msgs = messages(conversation_id)
    if fmt == "json":
        data: dict[str, Any] = {
            "id": conv.id,
            "title": conv.title,
            "model": conv.model_id,
            "system_prompt": conv.system_prompt,
            "created_at": conv.created_at,
            "messages": [
                {"role": m.role, "content": m.content, "created_at": m.created_at} for m in msgs
            ],
        }
        return json.dumps(data, indent=2, ensure_ascii=False)
    lines = [f"# {conv.title or 'Conversation'}", "", f"*{conv.model_id} · {conv.created_at}*", ""]
    if conv.system_prompt:
        lines += [f"> **System:** {conv.system_prompt}", ""]
    for m in msgs:
        lines += [f"## {m.role.capitalize()}", "", m.content, ""]
    return "\n".join(lines)


def _title(text: str) -> str:
    first = " ".join(text.split())
    return first if len(first) <= 60 else first[:57] + "..."


def _query(where: str, params: tuple[Any, ...], limit: int) -> list[Conversation]:
    sql = (
        "SELECT c.id, c.deployment_name, c.model_id, c.title, c.system_prompt, c.created_at, "
        "c.updated_at, (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id) "
        f"FROM conversations c {where} ORDER BY c.updated_at DESC, c.id DESC LIMIT ?"
    )
    with db.connect() as conn:
        rows = conn.execute(sql, (*params, limit)).fetchall()
    return [Conversation(*tuple(r)) for r in rows]
