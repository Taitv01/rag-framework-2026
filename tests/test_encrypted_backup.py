import os
import tarfile
import io

import pytest
from cryptography.exceptions import InvalidTag

from src.core.disaster_recovery import backup
from src.core.encrypted_backup import (
    backup_encrypted, extract_archive, read_key, restore_encrypted, seal,
    unseal, verify_encrypted,
)
from tests.recovery_helpers import FakeQdrant, state


def setup_paths(tmp_path):
    source, staging, bundle, envelope = [tmp_path / n for n in
                                        ("data", "staging", "bundle", "backup.enc")]
    state(source)
    staging.mkdir(mode=0o700)
    return source, staging, bundle, envelope


def test_encrypted_roundtrip_and_no_overwrite(tmp_path):
    source, staging, bundle, envelope = setup_paths(tmp_path)
    key = os.urandom(32)
    manifest = backup_encrypted(source, envelope, FakeQdrant(["main"]), key, staging)
    assert not list(staging.iterdir())
    assert b"checkpoint" not in envelope.read_bytes()
    assert verify_encrypted(envelope, key, staging) == manifest
    unseal(envelope, bundle, key, staging)
    assert (bundle / "state/manifest.json").read_bytes() == (source / "manifest.json").read_bytes()
    destination = FakeQdrant()
    restore_encrypted(envelope, tmp_path / "restored", destination, key, staging)
    assert destination.uploads == ["main"]
    with pytest.raises(ValueError):
        seal(bundle, envelope, key, staging)
    assert not list(staging.iterdir())


@pytest.mark.parametrize("damage", ["wrong-key", "ciphertext", "header", "tag", "truncate"])
def test_authentication_failure_before_qdrant_mutation(tmp_path, damage):
    source, staging, bundle, envelope = setup_paths(tmp_path)
    key = os.urandom(32)
    backup(source, bundle, FakeQdrant(["main"]))
    seal(bundle, envelope, key, staging)
    original = bytearray(envelope.read_bytes())
    if damage == "wrong-key":
        key = os.urandom(32)
    elif damage == "truncate":
        envelope.write_bytes(original[:-10])
    else:
        index = {"ciphertext": 80, "header": 12, "tag": -1}[damage]
        original[index] ^= 1
        envelope.write_bytes(original)
    target = FakeQdrant()
    with pytest.raises((InvalidTag, ValueError)):
        restore_encrypted(envelope, tmp_path / "restored", target, key, staging)
    assert target.uploads == []
    assert not (tmp_path / "restored").exists()
    assert not list(staging.iterdir())


@pytest.mark.parametrize("name", ["../escape", "/absolute", "state/../escape"])
def test_unsafe_archive_rejected(tmp_path, name):
    archive = tmp_path / "bad.tar"
    with tarfile.open(archive, "w") as tar:
        info = tarfile.TarInfo(name)
        info.size = 1
        tar.addfile(info, io.BytesIO(b"x"))
    with pytest.raises(ValueError, match="Unsafe"):
        extract_archive(archive, tmp_path / "extract")


def test_key_file_permissions_and_length(tmp_path):
    path = tmp_path / "key"
    path.write_bytes(os.urandom(32))
    path.chmod(0o600)
    assert len(read_key(path)) == 32
    path.chmod(0o644)
    with pytest.raises(ValueError):
        read_key(path)
    path.chmod(0o600)
    path.write_bytes(b"short")
    with pytest.raises(ValueError):
        read_key(path)


def test_randomized_envelopes(tmp_path):
    source, staging, bundle, envelope = setup_paths(tmp_path)
    key = os.urandom(32)
    backup(source, bundle, FakeQdrant(["main"]))
    seal(bundle, envelope, key, staging)
    another = tmp_path / "another.enc"
    seal(bundle, another, key, staging)
    assert envelope.read_bytes() != another.read_bytes()
    assert verify_encrypted(envelope, key, staging) == verify_encrypted(another, key, staging)
