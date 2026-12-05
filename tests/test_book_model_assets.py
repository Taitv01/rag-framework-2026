import hashlib
from pathlib import Path

import pytest

from src.core.book_model_assets import staged_book_model


REV = "a" * 40
ASSETS = {"config.json": b"{}", "tokenizer_config.json": b"{}", "model.safetensors": b"fixture"}
LOCK = {name: {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        for name, data in ASSETS.items()}


def download(model, *, revision, local_dir, allow_patterns, token):
    assert model == "fixture/model" and revision == REV and token is False
    assert allow_patterns == sorted(LOCK)
    root = Path(local_dir)
    for name, data in ASSETS.items():
        (root / name).write_bytes(data)
    (root / ".cache").mkdir()
    return str(root)


def test_staged_snapshot_exact_inventory_and_cleanup():
    with staged_book_model(download, "fixture/model", REV, LOCK) as root:
        assert root.name == REV
        assert {p.name for p in root.iterdir()} == set(LOCK)
        assert all(not p.is_symlink() for p in root.iterdir())
    assert not root.exists()


def test_staged_snapshot_rejects_same_size_tamper():
    def bad(*args, **kwargs):
        root = Path(download(*args, **kwargs))
        (root / "model.safetensors").write_bytes(b"changed")
        return root
    with pytest.raises(ValueError, match="digest mismatch"):
        with staged_book_model(bad, "fixture/model", REV, LOCK):
            pytest.fail("Unverified weights accepted")


def test_staged_snapshot_rejects_symlink(tmp_path):
    outside = tmp_path / "outside"
    outside.write_bytes(ASSETS["model.safetensors"])

    def bad(*args, **kwargs):
        root = Path(download(*args, **kwargs))
        asset = root / "model.safetensors"
        asset.unlink()
        asset.symlink_to(outside)
        return root
    with pytest.raises(ValueError, match="regular"):
        with staged_book_model(bad, "fixture/model", REV, LOCK):
            pytest.fail("Linked asset accepted")
