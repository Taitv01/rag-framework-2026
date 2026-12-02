"""Local model assets must be constrained before loading."""
import hashlib
import json

import pytest

from src.core.local_model_assets import verified_local_assets, verify_weight_digest


def make_assets(path):
    path.mkdir(parents=True)
    (path / "config.json").write_text("{}", encoding="utf-8")
    (path / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (path / "model.safetensors").write_bytes(b"fixture")
    return path


def test_plain_directory(tmp_path):
    path = make_assets(tmp_path / "model")
    assert verified_local_assets(path) == path.resolve()


def test_disallow_custom_code_and_extra_files(tmp_path):
    path = make_assets(tmp_path / "model")
    (path / "tokenizer_config.json").write_text(json.dumps({"auto_map": {"AutoTokenizer": "custom.Tokenizer"}}))
    with pytest.raises(ValueError, match="Custom"):
        verified_local_assets(path)
    (path / "tokenizer_config.json").write_text("{}")
    (path / "unsafe.py").write_text("print(1)")
    with pytest.raises(ValueError, match="Unexpected"):
        verified_local_assets(path)


def test_reject_external_link(tmp_path):
    path = make_assets(tmp_path / "model")
    target = tmp_path / "outside"
    target.write_bytes(b"data")
    (path / "model.safetensors").unlink()
    (path / "model.safetensors").symlink_to(target)
    with pytest.raises(ValueError, match="link"):
        verified_local_assets(path)


def test_hf_snapshot_blob_links(tmp_path):
    root = tmp_path / "cache"
    path = make_assets(root / "snapshots" / ("a" * 40))
    blobs = root / "blobs"
    blobs.mkdir()
    target = blobs / "weight"
    target.write_bytes(b"fixture")
    (path / "model.safetensors").unlink()
    (path / "model.safetensors").symlink_to(target)
    assert verified_local_assets(path) == path.resolve()


def test_invalid_weight_index(tmp_path):
    path = make_assets(tmp_path / "model")
    (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"layer": "../outside"}}))
    with pytest.raises(ValueError, match="index"):
        verified_local_assets(path)


def test_weight_digest_rejects_modified_bytes(tmp_path):
    path = make_assets(tmp_path / "model")
    expected = hashlib.sha256(b"fixture").hexdigest()
    assert verify_weight_digest(path, expected) == expected
    (path / "model.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest mismatch"):
        verify_weight_digest(path, expected)
