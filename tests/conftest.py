"""Isolate every test from the real machine: temp home, in-memory keyring, fake ~/.ssh."""

from collections.abc import Iterator
from pathlib import Path

import keyring
import keyring.backend
import keyring.errors
import pytest

from summon.core import paths


class MemoryKeyring(keyring.backend.KeyringBackend):
    priority = 1

    def __init__(self) -> None:
        super().__init__()  # type: ignore[no-untyped-call]
        self.store: dict[tuple[str, str], str] = {}

    def get_password(self, service: str, username: str) -> str | None:
        return self.store.get((service, username))

    def set_password(self, service: str, username: str, password: str) -> None:
        self.store[(service, username)] = password

    def delete_password(self, service: str, username: str) -> None:
        if self.store.pop((service, username), None) is None:
            raise keyring.errors.PasswordDeleteError(username)


@pytest.fixture(autouse=True)
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[MemoryKeyring]:
    monkeypatch.setenv("SUMMON_HOME", str(tmp_path / "home"))
    for var in ("VAST_API_KEY", "HF_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    import os

    for var in list(os.environ):
        if var.startswith("SUMMON_") and var != "SUMMON_HOME":
            monkeypatch.delenv(var)

    ssh_dir = tmp_path / "ssh"
    ssh_dir.mkdir()
    monkeypatch.setattr(paths, "ssh_dir", lambda: ssh_dir)

    previous = keyring.get_keyring()
    memory = MemoryKeyring()
    keyring.set_keyring(memory)
    try:
        yield memory
    finally:
        keyring.set_keyring(previous)


@pytest.fixture
def ssh_dir() -> Path:
    return paths.ssh_dir()


def make_key(directory: Path, name: str, key_type: str = "ssh-ed25519", body: str = "") -> Path:
    """Write a fake key pair (contents are placeholders, never real keys)."""
    private = directory / name
    private.write_text("PRIVATE-PLACEHOLDER\n", encoding="utf-8")
    blob = body or f"AAAA{name.upper()}"
    (directory / f"{name}.pub").write_text(f"{key_type} {blob} me@{name}\n", encoding="utf-8")
    return private
