"""SSH command construction, tunnels and engine-status parsing."""

import subprocess
from pathlib import Path
from typing import Any

import pytest

from summon.core.errors import SshError
from summon.deploy import remote
from summon.deploy.orchestrator import parse_status
from summon.deploy.remote import SshTarget, Tunnel

TARGET = SshTarget("1.2.3.4", 40022, Path("C:/Users/A B/.ssh/summon_ed25519"), Path("C:/x y/kh"))


def test_ssh_command_options(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(remote, "ssh_binary", lambda: "ssh")
    argv = TARGET.command("echo ok")
    assert argv[0] == "ssh" and argv[-2:] == ["root@1.2.3.4", "echo ok"]
    assert 'UserKnownHostsFile="C:/x y/kh"' in argv  # quoted: path has a space
    assert "BatchMode=yes" in argv and "IdentitiesOnly=yes" in argv
    assert argv[argv.index("-i") + 1] == str(Path("C:/Users/A B/.ssh/summon_ed25519"))
    tunnel = TARGET.tunnel_command(18000, 8000)
    assert "-N" in tunnel and "ExitOnForwardFailure=yes" in tunnel
    assert "127.0.0.1:18000:127.0.0.1:8000" in tunnel


def test_run_timeout_maps_to_124(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(remote, "ssh_binary", lambda: "ssh")

    def boom(*args: Any, **kwargs: Any) -> Any:
        raise subprocess.TimeoutExpired("ssh", 1)

    result = remote.run(TARGET, "true", timeout=1, runner=boom)
    assert result.returncode == 124


def test_first_reachable_prefers_order() -> None:
    other = SshTarget("ssh1.vast.ai", 20000, None, Path("kh"))
    calls: list[str] = []

    def fake(target: SshTarget, cmd: str, timeout: float = 0) -> Any:
        calls.append(target.host)
        code = 0 if target.host == "ssh1.vast.ai" else 255
        return subprocess.CompletedProcess([], code, "", "refused")

    found, err = remote.first_reachable([TARGET, other], fake)
    assert found is other and calls == ["1.2.3.4", "ssh1.vast.ai"] and err == ""
    found, err = remote.first_reachable([TARGET], fake)
    assert found is None and err == "refused"


class _Proc:
    def __init__(self, exit_code: int | None, stderr: str = "") -> None:
        self.exit_code = exit_code
        self.stderr = _Stream(stderr)
        self.terminated = False

    def poll(self) -> int | None:
        return self.exit_code

    def terminate(self) -> None:
        self.terminated = True
        self.exit_code = 0

    def wait(self, timeout: float = 0) -> int:
        return 0


class _Stream:
    def __init__(self, text: str) -> None:
        self.text = text

    def read(self) -> str:
        return self.text


def test_tunnel_open_and_close(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(remote, "ssh_binary", lambda: "ssh")
    proc = _Proc(None)
    opened: list[list[str]] = []
    checks = iter([False, True])  # port busy check, then listening
    monkeypatch.setattr(remote, "port_open", lambda port, **kw: next(checks))

    def popen(argv: list[str], **kwargs: Any) -> _Proc:
        opened.append(argv)
        return proc

    tunnel = Tunnel(TARGET, 8000, 18123, popen=popen).open(timeout=2)
    assert tunnel.alive() and tunnel.base_url == "http://127.0.0.1:18123"
    assert "127.0.0.1:18123:127.0.0.1:8000" in opened[0]
    tunnel.close()
    assert proc.terminated and not tunnel.alive()


def test_tunnel_reports_ssh_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(remote, "ssh_binary", lambda: "ssh")
    monkeypatch.setattr(remote, "port_open", lambda port, **kw: False)
    tunnel = Tunnel(TARGET, 8000, 18124, popen=lambda argv, **kw: _Proc(255, "Permission denied"))
    with pytest.raises(SshError) as info:
        tunnel.open(timeout=2)
    assert "Permission denied" in (info.value.hint or "")


def test_parse_status_collapses_progress_bars() -> None:
    out = (
        "INFO start\nmodel.safetensors: 10%\rmodel.safetensors: 55%\n"
        "__SUMMON_LOG__\n__SUMMON_EXIT__=\n"
    )
    status = parse_status(out)
    assert status.log_exists and status.exit_code is None
    assert status.last_line == "model.safetensors: 55%"
    assert parse_status("boom\n__SUMMON_EXIT__=1\n").exit_code == 1
    assert not parse_status("__SUMMON_EXIT__=\n").log_exists
