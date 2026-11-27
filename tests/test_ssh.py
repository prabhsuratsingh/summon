import shutil
from pathlib import Path

import pytest
from conftest import make_key

from summon.core import ssh
from summon.core.errors import SshError


def test_find_keys_orders_summon_then_ed25519(ssh_dir: Path) -> None:
    make_key(ssh_dir, "id_rsa", key_type="ssh-rsa")
    make_key(ssh_dir, "zeta_ed")
    make_key(ssh_dir, "summon_ed25519")
    names = [k.private_path.name for k in ssh.find_keys()]
    assert names == ["summon_ed25519", "zeta_ed", "id_rsa"]


def test_find_keys_skips_incomplete_and_unsupported(ssh_dir: Path) -> None:
    (ssh_dir / "orphan.pub").write_text("ssh-ed25519 AAAA x\n", encoding="utf-8")  # no private
    make_key(ssh_dir, "weird", key_type="ssh-dss")
    (ssh_dir / "server.pem").write_text("x", encoding="utf-8")
    assert ssh.find_keys() == []


def test_read_public_key_errors(ssh_dir: Path) -> None:
    with pytest.raises(SshError):
        ssh.read_public_key(ssh_dir / "missing")
    private = ssh_dir / "nopub"
    private.write_text("x", encoding="utf-8")
    with pytest.raises(SshError, match="Public key not found"):
        ssh.read_public_key(private)


def test_keypair_fields(ssh_dir: Path) -> None:
    pair = ssh.read_public_key(make_key(ssh_dir, "work"))
    assert pair.key_type == "ssh-ed25519"
    assert pair.comment == "me@work"
    assert pair.public_path.name == "work.pub"


def test_normalize_ignores_comment() -> None:
    assert ssh.normalize("ssh-ed25519 AAAAB a@b\n") == ssh.normalize("ssh-ed25519 AAAAB other")


@pytest.mark.skipif(shutil.which("ssh-keygen") is None, reason="ssh-keygen not installed")
def test_generate_key(ssh_dir: Path) -> None:
    pair = ssh.generate_key(ssh_dir / "summon_ed25519")
    assert pair.key_type == "ssh-ed25519"
    assert pair.comment == "summon"
    with pytest.raises(SshError, match="already exists"):
        ssh.generate_key(ssh_dir / "summon_ed25519")
