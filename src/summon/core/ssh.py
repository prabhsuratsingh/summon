"""Local SSH key discovery and generation.

summon only ever reads *public* keys (``*.pub``). Private keys are referenced by
path and handed to the system ``ssh`` binary later; their contents are never read.
"""

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from summon.core import paths
from summon.core.errors import SshError

_SUPPORTED_TYPES = ("ssh-ed25519", "ssh-rsa", "ecdsa-sha2-nistp256", "ecdsa-sha2-nistp384")


@dataclass(frozen=True)
class KeyPair:
    private_path: Path
    public_key: str  # one line: "<type> <base64> [comment]"

    @property
    def public_path(self) -> Path:
        return self.private_path.with_name(self.private_path.name + ".pub")

    @property
    def key_type(self) -> str:
        return self.public_key.split()[0]

    @property
    def comment(self) -> str:
        parts = self.public_key.split(maxsplit=2)
        return parts[2] if len(parts) == 3 else ""


def normalize(public_key: str) -> str:
    """``"<type> <base64>"`` without the comment, for comparing keys."""
    parts = public_key.strip().split()
    if len(parts) < 2:
        return public_key.strip()
    return f"{parts[0]} {parts[1]}"


def read_public_key(private_path: Path) -> KeyPair:
    pub = private_path.with_name(private_path.name + ".pub")
    if not private_path.exists():
        raise SshError(f"Private key not found: {private_path}")
    if not pub.exists():
        raise SshError(
            f"Public key not found: {pub}",
            hint="summon needs the matching .pub file next to the private key.",
        )
    line = pub.read_text(encoding="utf-8").strip().splitlines()[0]
    if not line.startswith(_SUPPORTED_TYPES):
        raise SshError(f"Unsupported key type in {pub}", hint="Use an ed25519 or RSA key.")
    return KeyPair(private_path=private_path, public_key=line)


def find_keys(ssh_dir: Path | None = None) -> list[KeyPair]:
    """Key pairs in ``~/.ssh`` that have both a private key and a supported ``.pub``.

    The summon key comes first, then ed25519, then the rest alphabetically.
    """
    directory = ssh_dir or paths.ssh_dir()
    if not directory.is_dir():
        return []
    found: list[KeyPair] = []
    for pub in sorted(directory.glob("*.pub")):
        private = pub.with_suffix("")
        if not private.exists():
            continue
        try:
            found.append(read_public_key(private))
        except (SshError, OSError, UnicodeDecodeError, IndexError):
            continue

    def rank(k: KeyPair) -> tuple[int, int, str]:
        return (
            0 if k.private_path.name == paths.default_ssh_key().name else 1,
            0 if k.key_type == "ssh-ed25519" else 1,
            k.private_path.name,
        )

    return sorted(found, key=rank)


def generate_key(path: Path | None = None, comment: str = "summon") -> KeyPair:
    """Create a passphrase-less ed25519 key pair with ``ssh-keygen``.

    No passphrase, because summon opens tunnels non-interactively.
    """
    target = path or paths.default_ssh_key()
    if target.exists():
        raise SshError(f"{target} already exists", hint="Pick it from the list instead.")
    keygen = shutil.which("ssh-keygen")
    if keygen is None:
        raise SshError(
            "ssh-keygen was not found on PATH",
            hint="Install OpenSSH (Windows: Settings > Apps > Optional features > OpenSSH Client).",
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        [keygen, "-t", "ed25519", "-N", "", "-C", comment, "-f", str(target)],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise SshError("ssh-keygen failed", hint=result.stderr.strip() or None)
    return read_public_key(target)


def ssh_command(host: str, port: int, key_path: Path | None, user: str = "root") -> list[str]:
    """Interactive SSH command for an instance."""
    cmd = ["ssh", "-p", str(port), "-o", "StrictHostKeyChecking=accept-new"]
    if key_path is not None:
        cmd += ["-i", str(key_path)]
    return [*cmd, f"{user}@{host}"]
