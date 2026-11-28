"""SSH to instances with the system ``ssh`` binary: one-off commands and port-forward tunnels.

Host keys: each Vast instance gets a fresh host key, and IPs/ports are reused between
customers, so a shared known_hosts file would soon raise "host key changed". Each
instance gets its own known_hosts file instead: the key is trusted on first connect
(there is no out-of-band way to verify it) and pinned for the rest of that instance's life.
"""

import contextlib
import shutil
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from summon.core import paths
from summon.core.errors import SshError


def ssh_binary() -> str:
    found = shutil.which("ssh")
    if found is None:
        raise SshError(
            "ssh was not found on PATH",
            hint="Install OpenSSH (Windows: Settings > Apps > Optional features > OpenSSH Client).",
        )
    return found


def known_hosts_file(instance_id: int) -> Path:
    return paths.data_dir() / "known_hosts" / f"instance-{instance_id}"


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def port_open(port: int, host: str = "127.0.0.1", timeout: float = 0.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _new_process_group() -> dict[str, Any]:
    """Keep Ctrl+C in the terminal from killing ssh: the app decides when tunnels close."""
    if sys.platform == "win32":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


@dataclass(frozen=True)
class SshTarget:
    host: str
    port: int
    key_path: Path | None
    known_hosts: Path
    user: str = "root"

    @property
    def destination(self) -> str:
        return f"{self.user}@{self.host}"

    def options(self) -> list[str]:
        self.known_hosts.parent.mkdir(parents=True, exist_ok=True)
        # Quoted: the path may contain spaces, and ssh splits this option on whitespace.
        known = f'UserKnownHostsFile="{self.known_hosts.as_posix()}"'
        args = [
            "-p", str(self.port),
            "-o", "BatchMode=yes",
            "-o", "ConnectTimeout=10",
            "-o", "StrictHostKeyChecking=accept-new",
            "-o", known,
            "-o", "LogLevel=ERROR",
            "-o", "ServerAliveInterval=15",
            "-o", "ServerAliveCountMax=3",
        ]  # fmt: skip
        if self.key_path is not None:
            args += ["-i", str(self.key_path), "-o", "IdentitiesOnly=yes"]
        return args

    def command(self, remote_command: str) -> list[str]:
        return [ssh_binary(), *self.options(), self.destination, remote_command]

    def tunnel_command(self, local_port: int, remote_port: int) -> list[str]:
        return [
            ssh_binary(),
            *self.options(),
            "-N",
            "-o", "ExitOnForwardFailure=yes",
            "-L", f"127.0.0.1:{local_port}:127.0.0.1:{remote_port}",
            self.destination,
        ]  # fmt: skip


Runner = Callable[..., "subprocess.CompletedProcess[str]"]


def run(
    target: SshTarget,
    remote_command: str,
    *,
    timeout: float = 30.0,
    runner: Runner = subprocess.run,
) -> "subprocess.CompletedProcess[str]":
    """Run ``remote_command``; a timeout comes back as returncode 124, like ``timeout(1)``."""
    argv = target.command(remote_command)
    try:
        return runner(
            argv,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            stdin=subprocess.DEVNULL,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(argv, 124, "", f"timed out after {timeout:.0f}s")


def first_reachable(
    targets: list[SshTarget], ssh_run: Callable[..., Any] = run
) -> tuple[SshTarget | None, str]:
    """The first target that runs a command, else ``(None, last error)``."""
    last_error = ""
    for target in targets:
        result = ssh_run(target, "echo ok", timeout=25)
        if getattr(result, "returncode", 1) == 0:
            return target, ""
        last_error = (getattr(result, "stderr", "") or "").strip()[-200:]
    return None, last_error


def targets_for(
    endpoints: list[tuple[str, int]], instance_id: int, key_path: Path | None
) -> list[SshTarget]:
    known = known_hosts_file(instance_id)
    return [SshTarget(host, port, key_path, known) for host, port in endpoints]


class Tunnel:
    """``ssh -N -L 127.0.0.1:<local>:127.0.0.1:<remote>`` as a managed child process."""

    def __init__(
        self,
        target: SshTarget,
        remote_port: int,
        local_port: int | None = None,
        *,
        popen: Callable[..., Any] = subprocess.Popen,
    ) -> None:
        self.target = target
        self.remote_port = remote_port
        self.local_port = local_port or free_port()
        self._popen = popen
        self._proc: Any = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.local_port}"

    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def open(self, timeout: float = 20.0) -> "Tunnel":
        if self.alive():
            return self
        if port_open(self.local_port):  # someone else took the port since we picked it
            self.local_port = free_port()
        self._proc = self._popen(
            self.target.tunnel_command(self.local_port, self.remote_port),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            **_new_process_group(),
        )
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                err = (self._proc.stderr.read() if self._proc.stderr else "").strip()
                self._proc = None
                raise SshError("The SSH tunnel closed right away", hint=err[-300:] or None)
            if port_open(self.local_port):
                return self
            time.sleep(0.2)
        self.close()
        raise SshError("The SSH tunnel did not come up in time")

    def ensure(self) -> "Tunnel":
        """Reopen if the ssh process died (laptop slept, Wi-Fi dropped...)."""
        return self if self.alive() else self.open()

    def close(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None or proc.poll() is not None:
            return
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(OSError):
                proc.kill()

    def __enter__(self) -> "Tunnel":
        return self.open()

    def __exit__(self, *exc: object) -> None:
        self.close()


class Heartbeat:
    """Run ``command`` on the instance every ``every_s`` seconds in a background thread
    (keeps the on-instance watchdog from treating an open tunnel as abandoned)."""

    def __init__(
        self,
        target: SshTarget,
        command: str,
        every_s: float = 300.0,
        ssh_run: Callable[..., Any] = run,
    ) -> None:
        self.target = target
        self.command = command
        self.every_s = every_s
        self.ssh_run = ssh_run
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _loop(self) -> None:
        while True:
            with contextlib.suppress(Exception):
                self.ssh_run(self.target, self.command, timeout=20)
            if self._stop.wait(self.every_s):
                return

    def __enter__(self) -> "Heartbeat":
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
