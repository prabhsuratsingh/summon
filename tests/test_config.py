import pytest

from summon.core import config, paths
from summon.core.errors import ConfigError


def test_defaults_without_file() -> None:
    settings = config.load()
    assert settings.chat.math == "unicode"
    assert settings.deploy.idle_timeout_minutes == 30
    assert settings.ssh.key_path is None
    assert not paths.config_file().exists()


def test_set_and_get_roundtrip() -> None:
    config.set_value("chat.math", "raw")
    config.set_value("budget.max_dph", "1.5")
    settings = config.load()
    assert settings.chat.math == "raw"
    assert settings.budget.max_dph == 1.5
    assert 'math = "raw"' in paths.config_file().read_text(encoding="utf-8")


def test_set_none_resets_to_default() -> None:
    config.set_value("chat.math", "raw")
    config.set_value("chat.math", "none")
    assert config.load().chat.math == "unicode"


def test_invalid_value_is_rejected_and_not_written() -> None:
    with pytest.raises(ConfigError):
        config.set_value("chat.math", "fancy")
    with pytest.raises(ConfigError):
        config.set_value("deploy.idle_timeout_minutes", "-5")
    assert not paths.config_file().exists()


def test_unknown_key() -> None:
    with pytest.raises(ConfigError):
        config.set_value("chat.colour", "blue")


def test_env_overrides_file(monkeypatch: pytest.MonkeyPatch) -> None:
    config.set_value("chat.math", "unicode")
    monkeypatch.setenv("SUMMON_CHAT__MATH", "raw")
    assert config.load().chat.math == "raw"
    # edits are based on the file, so the env override is never persisted
    assert config.file_settings().chat.math == "unicode"


def test_broken_file_gives_config_error() -> None:
    paths.config_file().parent.mkdir(parents=True)
    paths.config_file().write_text("chat = [not toml", encoding="utf-8")
    with pytest.raises(ConfigError):
        config.load()


def test_keys_lists_all_sections() -> None:
    keys = config.all_keys()
    assert {"ssh.key_path", "budget.max_dph", "deploy.default_engine", "chat.math"} <= set(keys)
