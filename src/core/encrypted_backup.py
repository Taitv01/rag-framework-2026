"""Authenticated offline recovery envelope, format RAGDR11.

AES-256-GCM with a fresh HKDF-derived key per envelope. Plaintext is staged
only on an operator-selected, trusted encrypted filesystem. Never extract or
publish a decrypted archive before GCM authentication succeeds.
"""
import os
import stat
import tarfile
import tempfile
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from src.core.disaster_recovery import (
    CHUNK, backup, files_under, publish, require, restore, sync_dir, verify, write_file,
)

MAGIC = b"RAGDR11\x00"
HEADER = len(MAGIC) + 32 + 12
TAG = 16
# GCM per-message limit is below 64 GiB; leave ample margin.
MAX_PLAINTEXT = 32 * 1024 ** 3


def read_key(path):
    """Read exactly 32 random bytes from an owner-only regular POSIX file."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid()
                and not info.st_mode & 0o077, "Key must be an owner-only regular file")
        key = stream.read(33)
    require(len(key) == 32, "Key must contain exactly 32 random bytes")
    return key


def derive(key, salt):
    require(isinstance(key, bytes) and len(key) == 32, "Invalid key length")
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=salt,
                info=b"rag-disaster-recovery-envelope-v1").derive(key)


def canonical(path):
    path = Path(path).absolute()
    require(path == path.resolve(), "Use canonical paths without symlinks")
    return path


@contextmanager
def private_stage(root):
    root = canonical(root)
    require(root.is_dir(), "Existing protected staging directory required")
    info = root.stat()
    require(info.st_uid == os.getuid() and not info.st_mode & 0o077,
            "Staging directory must be owner-only")
    with tempfile.TemporaryDirectory(prefix=".rag-dr-", dir=root) as tmp:
        yield Path(tmp)


def disjoint(a, b):
    require(a != b and not a.is_relative_to(b) and not b.is_relative_to(a),
            "Overlapping source, destination or staging paths")


def seal(bundle, output, key, staging):
    bundle, output, staging = map(canonical, (bundle, output, staging))
    disjoint(bundle, output)
    disjoint(bundle, staging)
    disjoint(output, staging)
    require(not output.exists(), "Encrypted backup already exists")
    require(output.parent.is_dir(), "Existing output directory required")
    manifest = verify(bundle)
    with private_stage(staging) as work:
        archive = work / "checkpoint.tar"
        members = files_under(bundle)
        require(sum(p.stat().st_size for p in members) <= MAX_PLAINTEXT,
                "Bundle exceeds encryption size limit")
        with tarfile.open(archive, "w", format=tarfile.PAX_FORMAT) as tar:
            for path in members:
                info = tar.gettarinfo(str(path), arcname=path.relative_to(bundle).as_posix())
                require(info.isfile(), "Only regular backup files are supported")
                info.uid = info.gid = 0
                info.uname = info.gname = ""
                info.mode = 0o600
                with path.open("rb") as stream:
                    tar.addfile(info, stream)
        require(archive.stat().st_size <= MAX_PLAINTEXT, "Archive exceeds encryption size limit")
        salt, nonce = os.urandom(32), os.urandom(12)
        header = MAGIC + salt + nonce
        ctx = Cipher(algorithms.AES(derive(key, salt)), modes.GCM(nonce)).encryptor()
        ctx.authenticate_additional_data(header)
        # Stage ciphertext on destination filesystem, publish without overwrite.
        with tempfile.TemporaryDirectory(prefix=".sealed-", dir=output.parent) as tmp:
            ciphertext = Path(tmp) / "envelope"
            def blocks():
                yield header
                with archive.open("rb") as stream:
                    for block in iter(lambda: stream.read(CHUNK), b""):
                        yield ctx.update(block)
                yield ctx.finalize()
                yield ctx.tag
            write_file(ciphertext, blocks())
            os.link(ciphertext, output)
            sync_dir(output.parent)
    return manifest


def decrypt_archive(envelope, archive, key):
    require(envelope.is_file() and not envelope.is_symlink(), "Regular envelope required")
    with envelope.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        length = size - HEADER - TAG
        require(0 < length <= MAX_PLAINTEXT, "Invalid encrypted archive length")
        header = stream.read(HEADER)
        require(header.startswith(MAGIC), "Unsupported encrypted backup format")
        salt, nonce = header[len(MAGIC):len(MAGIC)+32], header[-12:]
        stream.seek(-TAG, os.SEEK_END)
        tag = stream.read(TAG)
        stream.seek(HEADER)
        ctx = Cipher(algorithms.AES(derive(key, salt)), modes.GCM(nonce, tag)).decryptor()
        ctx.authenticate_additional_data(header)
        def blocks():
            remaining = length
            while remaining:
                block = stream.read(min(remaining, CHUNK))
                require(bool(block), "Truncated encrypted backup")
                remaining -= len(block)
                yield ctx.update(block)
            yield ctx.finalize()
        # Unauthenticated plaintext stays in private staging and is never parsed.
        write_file(archive, blocks())


def extract_archive(archive, root):
    root.mkdir(mode=0o700)
    seen = set()
    total = 0
    with tarfile.open(archive, "r:") as tar:
        for member in tar:
            name = PurePosixPath(member.name)
            require(member.isfile() and not name.is_absolute() and ".." not in name.parts
                    and name.parts and member.name == name.as_posix()
                    and "\\" not in member.name and member.name not in seen,
                    "Unsafe or duplicate archive member")
            seen.add(member.name)
            total += member.size
            require(0 <= member.size and total <= MAX_PLAINTEXT, "Archive size limit")
            stream = tar.extractfile(member)
            require(stream is not None, "Missing archive member")
            with stream:
                write_file(root.joinpath(*name.parts), iter(lambda: stream.read(CHUNK), b""))


@contextmanager
def opened(envelope, key, staging):
    envelope, staging = canonical(envelope), canonical(staging)
    disjoint(envelope, staging)
    with private_stage(staging) as work:
        archive = work / "checkpoint.tar"
        decrypt_archive(envelope, archive, key)
        root = work / "bundle"
        extract_archive(archive, root)
        archive.unlink()
        manifest = verify(root)
        yield root, manifest


def verify_encrypted(envelope, key, staging):
    with opened(envelope, key, staging) as (_, manifest):
        return manifest


def backup_encrypted(source, envelope, qdrant, key, staging):
    source, envelope, staging = map(canonical, (source, envelope, staging))
    disjoint(source, staging)
    disjoint(source, envelope)
    disjoint(envelope, staging)
    require(not envelope.exists() and envelope.parent.is_dir(), "New output file required")
    # Validate key before contacting Qdrant.
    require(isinstance(key, bytes) and len(key) == 32, "Invalid key length")
    with private_stage(staging) as work:
        bundle = work / "bundle"
        backup(source, bundle, qdrant)
        # seal needs a separate staging directory, disjoint from the bundle.
        scratch = work / "scratch"
        scratch.mkdir(mode=0o700)
        return seal(bundle, envelope, key, scratch)


def restore_encrypted(envelope, destination, qdrant, key, staging):
    envelope, destination, staging = map(canonical, (envelope, destination, staging))
    disjoint(destination, staging)
    disjoint(destination, envelope)
    require(not destination.exists(), "New destination required")
    with opened(envelope, key, staging) as (bundle, _):
        return restore(bundle, destination, qdrant)


def unseal(envelope, destination, key, staging):
    """Explicitly publish a plaintext bundle only after full authentication."""
    from src.core.disaster_recovery import copy_file
    envelope, destination, staging = map(canonical, (envelope, destination, staging))
    disjoint(destination, staging)
    disjoint(destination, envelope)
    require(not destination.exists() and destination.parent.is_dir(), "New destination required")
    with opened(envelope, key, staging) as (bundle, manifest):
        with tempfile.TemporaryDirectory(prefix=".unseal-", dir=destination.parent) as tmp:
            stage = Path(tmp) / "bundle"
            stage.mkdir(mode=0o700)
            for path in files_under(bundle):
                copy_file(path, stage / path.relative_to(bundle))
            verify(stage)
            publish(stage, destination)
        return manifest
