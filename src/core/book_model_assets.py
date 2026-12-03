"""Isolated provisioning for the book benchmark; never relax the model lock."""
from contextlib import contextmanager
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from src.core.local_model_assets import verify_locked_snapshot


@contextmanager
def staged_book_model(download, model, revision, manifest):
    """Download to a fresh local directory, then verify a regular-file snapshot.

    The downloader is trusted provisioning code, not user input. The temporary
    directory remains alive until the caller finishes inference. Do not follow
    cache symlinks, accept remote code, or change the existing SHA256 lock.
    """
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Invalid model revision")
    if not isinstance(manifest, dict) or not manifest or any(
        not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name)
        for name in manifest
    ):
        raise ValueError("Invalid model inventory")
    with TemporaryDirectory(prefix="rag-book-model-") as tmp:
        root = Path(tmp).resolve()
        incoming = root / "download"
        incoming.mkdir()
        result = Path(download(model, revision=revision, local_dir=str(incoming),
                               allow_patterns=sorted(manifest), token=False))
        if incoming.is_symlink() or result.resolve(strict=True) != incoming:
            raise ValueError("Unexpected download directory")
        target = root / revision
        target.mkdir()
        for name in sorted(manifest):
            source = incoming / name
            if source.is_symlink() or not source.is_file() or source.resolve().parent != incoming:
                raise ValueError("Expected regular downloaded model asset")
            if source.stat().st_size != manifest[name]["size"]:
                raise ValueError("Snapshot asset size mismatch")
            source.rename(target / name)
        verify_locked_snapshot(target, revision, manifest)
        yield target
