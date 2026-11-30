"""Non-secret settings, stored in ``config.toml``.

Precedence (highest first): environment variables (``SUMMON_<SECTION>__<KEY>``,
e.g. ``SUMMON_CHAT__MATH=raw``), then the config file, then defaults.
Secrets never live here; see :mod:`summon.core.secrets`.
"""

import tomllib
from pathlib import Path
from typing import Any, Literal

import tomli_w
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)

from summon.core import paths
from summon.core.errors import ConfigError

EngineName = Literal["vllm", "sglang", "ollama", "llamacpp"]
MathMode = Literal["unicode", "raw"]


class SshSettings(BaseModel):
    key_path: Path | None = Field(
        default=None, description="Private SSH key used to reach Vast instances."
    )


class BudgetSettings(BaseModel):
    max_dph: float = Field(default=2.0, ge=0, description="Refuse offers above this $/hour.")
    min_balance: float = Field(default=1.0, ge=0, description="Warn below this credit balance.")
    min_hours: float = Field(
        default=0.25, ge=0, description="Refuse to deploy if credit lasts less than this (hours)."
    )


class DeploySettings(BaseModel):
    idle_timeout_minutes: int = Field(
        default=30, ge=0, description="Destroy after this many idle minutes (0 = never)."
    )
    orphan_timeout_minutes: int = Field(
        default=120,
        ge=0,
        description="Instance destroys itself after this long without contact (0 = never).",
    )
    download_stall_minutes: int = Field(
        default=10,
        ge=0,
        description="Weight download with no progress this long counts as stuck (0 = never).",
    )
    max_download_minutes: int = Field(
        default=45,
        ge=0,
        description="Warn when the weight download will take longer than this (0 = never).",
    )
    idle_action: Literal["destroy", "pause"] = Field(
        default="destroy",
        description="What the idle timeout does: destroy, or pause (keeps image and weights).",
    )
    destroy_on_exit: bool = Field(
        default=True, description="Offer to destroy the instance when chat ends."
    )
    default_engine: EngineName | None = Field(
        default=None, description="Preselected engine in the deploy wizard."
    )
    race_hosts: int = Field(
        default=1,
        ge=1,
        le=3,
        description="Rent this many hosts per deploy and keep the first one up (1 = no race).",
    )
    # China: huggingface.co is often unreachable from there, so model downloads fail.
    exclude_countries: list[str] = Field(
        default_factory=lambda: ["CN"],
        description="Never offer hosts in these countries: 2-letter codes, comma-separated "
        "('off' = none). --country overrides it.",
    )

    @field_validator("exclude_countries", mode="before")
    @classmethod
    def _country_list(cls, value: Any) -> Any:
        if isinstance(value, str):
            if value.strip().lower() == "off":
                return []
            value = value.split(",")
        if isinstance(value, list):
            return [str(c).strip().upper() for c in value if str(c).strip()]
        return value


class ChatSettings(BaseModel):
    math: MathMode = Field(default="unicode", description="How LaTeX math is displayed.")
    temperature: float = Field(default=0.7, ge=0, le=2)
    max_tokens: int | None = Field(
        default=None,
        gt=0,
        description="Cap on tokens per reply (unset: as much as the context has room for).",
    )
    system_prompt: str | None = None
    files_dir: str | None = Field(
        default=None, description="Where /save writes files (default: Downloads/summon)."
    )


class ConfigModel(BaseModel):
    """The settings schema as plain data: what the config file holds, no env or file loading."""

    model_config = ConfigDict(extra="ignore")

    ssh: SshSettings = Field(default_factory=SshSettings)
    budget: BudgetSettings = Field(default_factory=BudgetSettings)
    deploy: DeploySettings = Field(default_factory=DeploySettings)
    chat: ChatSettings = Field(default_factory=ChatSettings)


class Settings(BaseSettings, ConfigModel):
    """Effective settings: env overrides + config file + defaults (see :func:`load`)."""

    model_config = SettingsConfigDict(
        env_prefix="SUMMON_",
        env_nested_delimiter="__",
        extra="ignore",
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            init_settings,
            env_settings,
            TomlConfigSettingsSource(settings_cls, toml_file=paths.config_file()),
        )


def load() -> Settings:
    """Effective settings: env overrides + file + defaults."""
    try:
        return Settings()
    except (ValidationError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(
            f"Invalid configuration in {paths.config_file()}",
            hint=f"Fix or delete the file. Details: {exc}",
        ) from exc


def _read_file() -> dict[str, Any]:
    path = paths.config_file()
    if not path.exists():
        return {}
    try:
        with path.open("rb") as fh:
            return tomllib.load(fh)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"Cannot parse {path}", hint=str(exc)) from exc


def _write_file(settings: ConfigModel) -> None:
    path = paths.config_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    # Defaults are left out: written down, they would pin old values when a default changes.
    data = settings.model_dump(mode="json", exclude_none=True, exclude_defaults=True)
    path.write_text(tomli_w.dumps(data), encoding="utf-8")


def file_settings() -> ConfigModel:
    """Settings from the file only (no env overrides) - the base for edits."""
    try:
        return ConfigModel.model_validate(_read_file())
    except ValidationError as exc:
        raise ConfigError(f"Invalid configuration in {paths.config_file()}", hint=str(exc)) from exc


def defaults() -> ConfigModel:
    return ConfigModel()


def save(settings: ConfigModel) -> None:
    _write_file(settings)


def all_keys() -> list[str]:
    """All settable dotted keys, e.g. ``chat.math``."""
    out: list[str] = []
    for section, field in ConfigModel.model_fields.items():
        annotation = field.annotation
        if isinstance(annotation, type) and issubclass(annotation, BaseModel):
            out.extend(f"{section}.{name}" for name in annotation.model_fields)
    return out


def _split(key: str) -> tuple[str, str]:
    if key not in all_keys():
        raise ConfigError(f"Unknown setting '{key}'", hint="Run `summon config show` to list keys.")
    section, name = key.split(".", 1)
    return section, name


def get_value(settings: ConfigModel, key: str) -> Any:
    section, name = _split(key)
    return getattr(getattr(settings, section), name)


def set_value(key: str, raw: str) -> ConfigModel:
    """Validate and persist one setting. ``raw`` is parsed by pydantic (``"none"`` clears it)."""
    section, name = _split(key)
    data = _read_file()
    section_data = dict(data.get(section, {}))
    if raw.strip().lower() in {"none", "null", ""}:
        section_data.pop(name, None)
    else:
        section_data[name] = raw
    data[section] = section_data
    try:
        updated = ConfigModel.model_validate(data)
    except ValidationError as exc:
        errors = "; ".join(e["msg"] for e in exc.errors())
        raise ConfigError(f"Invalid value for {key}: {raw!r}", hint=errors) from exc
    _write_file(updated)
    return updated
