"""Build a VastClient from stored credentials."""

from summon.core import secrets
from summon.core.errors import AuthError
from summon.core.secrets import Secret
from summon.providers.vast.client import VastClient


def client_from_secrets() -> VastClient:
    key = secrets.get(Secret.VAST_API_KEY)
    if not key:
        raise AuthError("No Vast.ai API key configured", hint="Run `summon init` first.")
    return VastClient(key)
