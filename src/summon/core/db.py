"""Local SQLite database (``<data dir>/summon.db``).

Deployments (Phase 4, final cost added in Phase 6), conversations and messages (Phase 5).
Schema changes are numbered migrations tracked with ``PRAGMA user_version``.
"""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, fields
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from summon.core import paths

# "paused": stopped on Vast with its disk kept (image + weights), billing storage only
PAUSED = "paused"
ACTIVE = ("creating", "pulling_image", "connecting", "downloading", "loading", "ready", PAUSED)
FAILED = "failed"
DESTROYED = "destroyed"

_MIGRATIONS: tuple[str, ...] = (
    """
    CREATE TABLE deployments (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL UNIQUE,
        model_id TEXT NOT NULL,
        model_file TEXT,
        engine TEXT NOT NULL,
        served_name TEXT NOT NULL,
        context INTEGER NOT NULL,
        num_gpus INTEGER NOT NULL DEFAULT 1,
        offer_id INTEGER,
        machine_id INTEGER,
        instance_id INTEGER,
        gpu_name TEXT,
        dph REAL,
        remote_port INTEGER NOT NULL,
        local_port INTEGER,
        status TEXT NOT NULL,
        error TEXT,
        created_at TEXT NOT NULL,
        ready_at TEXT,
        destroyed_at TEXT,
        last_activity_at TEXT
    );
    CREATE INDEX deployments_instance ON deployments(instance_id);
    """,
    """
    CREATE TABLE conversations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        deployment_name TEXT,
        model_id TEXT NOT NULL,
        title TEXT,
        system_prompt TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    );
    CREATE TABLE messages (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
        role TEXT NOT NULL,
        content TEXT NOT NULL,
        prompt_tokens INTEGER,
        completion_tokens INTEGER,
        created_at TEXT NOT NULL
    );
    CREATE INDEX messages_conversation ON messages(conversation_id, id);
    """,
    """
    ALTER TABLE deployments ADD COLUMN cost_usd REAL;
    """,
    """
    ALTER TABLE deployments ADD COLUMN interruptible INTEGER NOT NULL DEFAULT 0;
    """,
    """
    ALTER TABLE deployments ADD COLUMN storage_dph REAL;
    ALTER TABLE deployments ADD COLUMN running_since TEXT;
    ALTER TABLE deployments ADD COLUMN paused_at TEXT;
    """,
    """
    ALTER TABLE deployments ADD COLUMN chat_mode TEXT NOT NULL DEFAULT 'chat';
    """,
)


def now() -> str:
    return datetime.now(tz=UTC).isoformat(timespec="seconds")


@dataclass
class Deployment:
    name: str
    model_id: str
    engine: str
    served_name: str
    context: int
    remote_port: int
    status: str
    created_at: str
    num_gpus: int = 1
    model_file: str | None = None
    offer_id: int | None = None
    machine_id: int | None = None
    instance_id: int | None = None
    gpu_name: str | None = None
    dph: float | None = None
    local_port: int | None = None
    error: str | None = None
    ready_at: str | None = None
    destroyed_at: str | None = None
    last_activity_at: str | None = None
    cost_usd: float | None = None  # final estimate, recorded when destroyed
    interruptible: bool = False  # rented at a bid price; can be outbid and stopped
    storage_dph: float | None = None  # $/hr for the disk alone (what a paused instance costs)
    # Pause/resume bookkeeping. ``cost_usd`` holds the cost of finished stretches; the
    # current stretch runs from ``running_since`` (set on resume) or ``paused_at``.
    running_since: str | None = None
    paused_at: str | None = None
    chat_mode: str = "chat"  # "transcript" for models without a chat template (base models)
    id: int | None = None

    @property
    def is_active(self) -> bool:
        return self.status in ACTIVE

    @property
    def label(self) -> str:
        """The Vast instance label: lets `summon` find its instances again."""
        return f"summon:{self.name}"


_COLUMNS = [f.name for f in fields(Deployment) if f.name != "id"]


def db_path() -> Path:
    return paths.data_dir() / "summon.db"


@contextmanager
def connect(path: Path | None = None) -> Iterator[sqlite3.Connection]:
    target = path or db_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(target)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        _migrate(conn)
        with conn:  # commit on success, roll back on error
            yield conn
    finally:
        conn.close()


def _migrate(conn: sqlite3.Connection) -> None:
    version = int(conn.execute("PRAGMA user_version").fetchone()[0])
    for index in range(version, len(_MIGRATIONS)):
        conn.executescript(_MIGRATIONS[index])
        conn.execute(f"PRAGMA user_version = {index + 1}")
    conn.commit()


def _row(row: sqlite3.Row) -> Deployment:
    values = {k: row[k] for k in row.keys()}  # noqa: SIM118 - Row has no __iter__ keys
    values["interruptible"] = bool(values.get("interruptible"))
    return Deployment(**values)


def insert(dep: Deployment) -> Deployment:
    values = {k: getattr(dep, k) for k in _COLUMNS}
    with connect() as conn:
        cur = conn.execute(
            f"INSERT INTO deployments ({', '.join(values)}) "
            f"VALUES ({', '.join('?' for _ in values)})",
            list(values.values()),
        )
        dep.id = cur.lastrowid
    return dep


def update(dep: Deployment, **changes: Any) -> Deployment:
    """Set fields on ``dep`` and persist them."""
    unknown = set(changes) - set(_COLUMNS)
    if unknown:
        raise ValueError(f"Unknown deployment fields: {sorted(unknown)}")
    for key, value in changes.items():
        setattr(dep, key, value)
    if changes:
        assignments = ", ".join(f"{k} = ?" for k in changes)
        with connect() as conn:
            conn.execute(
                f"UPDATE deployments SET {assignments} WHERE name = ?",
                [*changes.values(), dep.name],
            )
    return dep


def get(ref: str) -> Deployment | None:
    """By name, or by Vast instance id."""
    with connect() as conn:
        row = conn.execute("SELECT * FROM deployments WHERE name = ?", (ref,)).fetchone()
        if row is None and ref.isdigit():
            row = conn.execute(
                "SELECT * FROM deployments WHERE instance_id = ? ORDER BY id DESC LIMIT 1",
                (int(ref),),
            ).fetchone()
    return _row(row) if row else None


def list_all(active_only: bool = False) -> list[Deployment]:
    query = "SELECT * FROM deployments"
    params: tuple[Any, ...] = ()
    if active_only:
        query += f" WHERE status IN ({', '.join('?' for _ in ACTIVE)})"
        params = ACTIVE
    with connect() as conn:
        rows = conn.execute(query + " ORDER BY id DESC", params).fetchall()
    return [_row(r) for r in rows]


def name_taken(name: str) -> bool:
    with connect() as conn:
        return (
            conn.execute("SELECT 1 FROM deployments WHERE name = ?", (name,)).fetchone() is not None
        )
