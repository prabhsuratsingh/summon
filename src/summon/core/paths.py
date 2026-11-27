"""Filesystem locations.

By default these follow OS conventions (via platformdirs). Setting ``SUMMON_HOME``
puts everything under one directory instead, which tests and portable setups use.
"""

import os
from pathlib import Path

from platformdirs import user_config_path, user_data_path

APP_NAME = "summon"


def _home_override() -> Path | None:
    value = os.environ.get("SUMMON_HOME")
    return Path(value).expanduser() if value else None


def config_dir() -> Path:
    home = _home_override()
    return home / "config" if home else user_config_path(APP_NAME, appauthor=False)


def data_dir() -> Path:
    home = _home_override()
    return home / "data" if home else user_data_path(APP_NAME, appauthor=False)


def config_file() -> Path:
    return config_dir() / "config.toml"


def secrets_file() -> Path:
    """Fallback secret store, used only when no OS keyring is available."""
    return config_dir() / "secrets.json"


def ssh_dir() -> Path:
    return Path.home() / ".ssh"


def default_ssh_key() -> Path:
    """Private key path summon generates when the user asks for a dedicated key."""
    return ssh_dir() / "summon_ed25519"
