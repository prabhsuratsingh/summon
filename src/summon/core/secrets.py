"""Credential storage.

Secrets go to the OS keyring (Windows Credential Manager, macOS Keychain,
Secret Service on Linux). If no keyring is usable, they fall back to a JSON file
in the config directory with owner-only permissions where the OS supports it.
Environment variables always win, so CI and one-off runs need no stored secrets.
"""

import contextlib
import json
import os
import stat
from enum import StrEnum
from typing import Literal, Protocol

import keyring
import keyring.errors
from keyring.backends import fail

from summon.core import paths

SERVICE = "summon"

Source = Literal["env", "keyring", "file"]


class Secret(StrEnum):
    VAST_API_KEY = "vast_api_key"
    HF_TOKEN = "hf_token"

    @property
    def env_var(self) -> str:
        return self.value.upper()

    @property
    def label(self) -> str:
        return {"vast_api_key": "Vast.ai API key", "hf_token": "Hugging Face token"}[self.value]


class _Store(Protocol):
    name: Source

    def get(self, key: str) -> str | None: ...
    def set(self, key: str, value: str) -> None: ...
    def delete(self, key: str) -> None: ...


class _KeyringStore:
    name: Source = "keyring"

    def get(self, key: str) -> str | None:
        return keyring.get_password(SERVICE, key)

    def set(self, key: str, value: str) -> None:
        keyring.set_password(SERVICE, key, value)

    def delete(self, key: str) -> None:
        with contextlib.suppress(keyring.errors.PasswordDeleteError):
            keyring.delete_password(SERVICE, key)


class _FileStore:
    name: Source = "file"

    def _read(self) -> dict[str, str]:
        path = paths.secrets_file()
        if not path.exists():
            return {}
        data = json.loads(path.read_text(encoding="utf-8"))
        return {str(k): str(v) for k, v in data.items()}

    def _write(self, data: dict[str, str]) -> None:
        path = paths.secrets_file()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        with contextlib.suppress(OSError):  # best effort; Windows ignores most mode bits
            os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)

    def get(self, key: str) -> str | None:
        return self._read().get(key)

    def set(self, key: str, value: str) -> None:
        data = self._read()
        data[key] = value
        self._write(data)

    def delete(self, key: str) -> None:
        data = self._read()
        if data.pop(key, None) is not None:
            self._write(data)


def _store() -> _Store:
    if isinstance(keyring.get_keyring(), fail.Keyring):
        return _FileStore()
    return _KeyringStore()


def get(secret: Secret) -> str | None:
    """The secret's value: environment variable first, then the store."""
    env = os.environ.get(secret.env_var)
    if env:
        return env
    return _store().get(secret.value)


def source(secret: Secret) -> Source | None:
    """Where :func:`get` would read the secret from, or ``None`` if it is not set."""
    if os.environ.get(secret.env_var):
        return "env"
    store = _store()
    return store.name if store.get(secret.value) else None


def put(secret: Secret, value: str) -> Source:
    store = _store()
    store.set(secret.value, value.strip())
    return store.name


def delete(secret: Secret) -> None:
    _store().delete(secret.value)


def mask(value: str) -> str:
    """Show just enough of a secret to recognise it."""
    value = value.strip()
    if len(value) <= 10:
        return "*" * len(value)
    return f"{value[:4]}...{value[-4:]}"
