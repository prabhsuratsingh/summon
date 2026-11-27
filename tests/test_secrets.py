import json

import keyring
import pytest
from conftest import MemoryKeyring
from keyring.backends import fail

from summon.core import paths, secrets
from summon.core.secrets import Secret


def test_put_get_delete_in_keyring(isolated: MemoryKeyring) -> None:
    assert secrets.get(Secret.VAST_API_KEY) is None
    assert secrets.source(Secret.VAST_API_KEY) is None
    assert secrets.put(Secret.VAST_API_KEY, "  abc123  ") == "keyring"
    assert secrets.get(Secret.VAST_API_KEY) == "abc123"
    assert secrets.source(Secret.VAST_API_KEY) == "keyring"
    assert isolated.store[("summon", "vast_api_key")] == "abc123"
    secrets.delete(Secret.VAST_API_KEY)
    secrets.delete(Secret.VAST_API_KEY)  # deleting twice is fine
    assert secrets.get(Secret.VAST_API_KEY) is None


def test_env_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    secrets.put(Secret.HF_TOKEN, "stored")
    monkeypatch.setenv("HF_TOKEN", "from-env")
    assert secrets.get(Secret.HF_TOKEN) == "from-env"
    assert secrets.source(Secret.HF_TOKEN) == "env"


def test_file_fallback_without_keyring() -> None:
    keyring.set_keyring(fail.Keyring())  # type: ignore[no-untyped-call]
    assert secrets.put(Secret.HF_TOKEN, "hf_xyz") == "file"
    assert secrets.get(Secret.HF_TOKEN) == "hf_xyz"
    assert json.loads(paths.secrets_file().read_text(encoding="utf-8")) == {"hf_token": "hf_xyz"}
    secrets.delete(Secret.HF_TOKEN)
    assert secrets.get(Secret.HF_TOKEN) is None


def test_mask() -> None:
    assert secrets.mask("abcdefghijklmnop") == "abcd...mnop"
    assert secrets.mask("short") == "*****"


def test_labels_and_env_names() -> None:
    assert Secret.VAST_API_KEY.env_var == "VAST_API_KEY"
    assert Secret.HF_TOKEN.label == "Hugging Face token"
