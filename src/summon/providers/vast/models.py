"""Response models for the Vast.ai REST API (https://docs.vast.ai/api-reference/).

Field names follow the live API, which differs from the published docs in places.
Unknown fields are dropped: ``/users/current/`` echoes the API key back, and it
should not linger in memory or end up in a log.
"""

from pydantic import BaseModel, ConfigDict


class VastUser(BaseModel):
    """``GET /users/current/``."""

    model_config = ConfigDict(extra="ignore")

    id: int | None = None
    email: str | None = None
    username: str | None = None
    balance: float | None = None
    credit: float | None = None  # prepaid credit; not in the docs, returned by the live API

    @property
    def available_credit(self) -> float | None:
        """Prepaid credit if reported, otherwise the documented ``balance``."""
        return self.credit if self.credit is not None else self.balance

    @property
    def display_name(self) -> str:
        return self.email or self.username or f"user {self.id}"


class VastSshKey(BaseModel):
    """An SSH key. The live API uses ``public_key``; the docs show ``key`` for listings."""

    model_config = ConfigDict(extra="ignore")

    id: int
    key: str | None = None
    public_key: str | None = None

    @property
    def text(self) -> str:
        return self.public_key or self.key or ""
