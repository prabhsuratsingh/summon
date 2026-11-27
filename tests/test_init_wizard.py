import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TypeVar

import httpx
from conftest import make_key
from rich.console import Console

from summon.core import config, secrets, ssh
from summon.core.errors import AuthError
from summon.core.secrets import Secret
from summon.hub.auth import HfIdentity
from summon.providers.vast.client import VastClient
from summon.ui import init_wizard
from summon.ui.init_wizard import Deps

T = TypeVar("T")


class ScriptedPrompter:
    """Answers prompts from a list, in order."""

    def __init__(self, answers: list[Any]) -> None:
        self.answers = list(answers)
        self.asked: list[str] = []

    def _next(self, message: str) -> Any:
        self.asked.append(message)
        assert self.answers, f"unexpected prompt: {message}"
        return self.answers.pop(0)

    def secret(self, message: str) -> str:
        return str(self._next(message))

    def text(self, message: str, default: str = "") -> str:
        return str(self._next(message))

    def confirm(self, message: str, default: bool = True) -> bool:
        return bool(self._next(message))

    def select(self, message: str, choices: Sequence[tuple[str, T]], default: T | None = None) -> T:
        answer = self._next(message)
        values = [v for _, v in choices]
        assert answer in values, f"{answer!r} not in {values!r}"
        return answer  # type: ignore[no-any-return]


class FakeVast:
    """In-memory Vast API behind an httpx MockTransport."""

    def __init__(self, good_key: str = "vast-good-key-123") -> None:
        self.good_key = good_key
        self.keys: list[dict[str, Any]] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.headers["Authorization"] != f"Bearer {self.good_key}":
            return httpx.Response(401, json={"msg": "bad"})
        if request.url.path.endswith("/users/current/"):
            return httpx.Response(200, json={"id": 1, "email": "me@example.com", "credit": 9.5})
        if request.url.path.endswith("/ssh/") and request.method == "GET":
            return httpx.Response(200, json=self.keys) if self.keys else httpx.Response(404)
        if request.url.path.endswith("/ssh/") and request.method == "POST":
            body = json.loads(request.content)
            item = {"id": len(self.keys) + 1, "public_key": body["ssh_key"]}
            self.keys.append(item)
            return httpx.Response(200, json={"success": True, "key": item})
        return httpx.Response(404)

    def factory(self, key: str) -> VastClient:
        return VastClient(key, transport=httpx.MockTransport(self.handler))


def fake_hf(token: str) -> HfIdentity:
    if token != "hf_good_token_456":
        raise AuthError("Hugging Face rejected the token")
    return HfIdentity("alice", "read")


def _console() -> Console:
    return Console(record=True, width=120)


def test_full_wizard_with_retry_and_existing_key(ssh_dir: Path) -> None:
    key_path = make_key(ssh_dir, "id_ed25519")
    vast = FakeVast()
    prompter = ScriptedPrompter(
        [
            "wrong-key-0000000",  # vast key, rejected
            True,  # try again
            "vast-good-key-123",  # vast key, accepted
            "hf_good_token_456",  # hf token
            str(key_path),  # pick existing ssh key
        ]
    )
    deps = Deps(vast=vast.factory, hf_whoami=fake_hf)
    results = init_wizard.run_init(_console(), prompter, deps)

    assert secrets.get(Secret.VAST_API_KEY) == "vast-good-key-123"
    assert secrets.get(Secret.HF_TOKEN) == "hf_good_token_456"
    assert config.load().ssh.key_path == key_path
    assert [k["public_key"] for k in vast.keys] == ["ssh-ed25519 AAAAID_ED25519 me@id_ed25519"]
    assert all(r.ok for r in results)
    assert prompter.answers == []


def test_rerun_keeps_saved_values_and_skips_hf(ssh_dir: Path) -> None:
    key_path = make_key(ssh_dir, "id_ed25519")
    vast = FakeVast()
    vast.keys.append({"id": 1, "public_key": "ssh-ed25519 AAAAID_ED25519 other-comment"})
    secrets.put(Secret.VAST_API_KEY, "vast-good-key-123")
    prompter = ScriptedPrompter([True, "", str(key_path)])  # keep vast, skip hf, pick key
    console = _console()
    init_wizard.run_init(console, prompter, Deps(vast=vast.factory, hf_whoami=fake_hf))

    assert secrets.get(Secret.HF_TOKEN) is None
    assert len(vast.keys) == 1  # already registered, not duplicated
    assert "already on your Vast account" in console.export_text()


def test_generate_option_offered_and_used(ssh_dir: Path, monkeypatch: Any) -> None:
    vast = FakeVast()
    generated: list[Path] = []

    def fake_generate(path: Path | None = None, comment: str = "summon") -> Any:
        assert path is not None
        generated.append(path)
        return make_key(ssh_dir, path.name) and ssh.read_public_key(path)

    monkeypatch.setattr(ssh, "generate_key", fake_generate)
    prompter = ScriptedPrompter(["vast-good-key-123", "", "__generate__"])
    init_wizard.run_init(_console(), prompter, Deps(vast=vast.factory, hf_whoami=fake_hf))

    assert generated == [ssh_dir / "summon_ed25519"]
    assert config.load().ssh.key_path == ssh_dir / "summon_ed25519"
    assert len(vast.keys) == 1


def test_env_key_is_used_but_not_stored(ssh_dir: Path, monkeypatch: Any, isolated: Any) -> None:
    key_path = make_key(ssh_dir, "id_ed25519")
    monkeypatch.setenv("VAST_API_KEY", "vast-good-key-123")
    vast = FakeVast()
    prompter = ScriptedPrompter(["", str(key_path)])
    init_wizard.run_init(_console(), prompter, Deps(vast=vast.factory, hf_whoami=fake_hf))
    assert ("summon", "vast_api_key") not in isolated.store


def test_check_reports_missing_everything() -> None:
    results = init_wizard.run_check(Deps(vast=FakeVast().factory, hf_whoami=fake_hf))
    by_name = {r.name: r for r in results}
    assert not by_name["Vast.ai API key"].ok
    assert by_name["Hugging Face token"].ok  # optional
    assert not by_name["SSH key"].ok


def test_check_flags_key_not_on_vast(ssh_dir: Path) -> None:
    key_path = make_key(ssh_dir, "id_ed25519")
    secrets.put(Secret.VAST_API_KEY, "vast-good-key-123")
    config.set_value("ssh.key_path", str(key_path))
    results = init_wizard.run_check(Deps(vast=FakeVast().factory, hf_whoami=fake_hf))
    ssh_result = next(r for r in results if r.name == "SSH key")
    assert ssh_result.ok and "NOT on Vast" in ssh_result.detail
