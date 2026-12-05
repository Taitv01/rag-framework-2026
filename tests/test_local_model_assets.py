"""Local model assets must be constrained before loading."""
import hashlib
import json

import pytest

from src.core.local_model_assets import verified_local_assets, verify_weight_digest, verify_snapshot_manifest, verify_locked_snapshot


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


def test_snapshot_manifest_exact_coverage_and_tamper(tmp_path):
    path = make_assets(tmp_path / ("a" * 40))
    expected = hashlib.sha256(b"fixture").hexdigest()
    records = {}
    for p in path.iterdir():
        data = p.read_bytes()
        records[p.name] = {"size": len(data), "algorithm": "sha256",
                           "digest": hashlib.sha256(data).hexdigest()}
    assert verify_snapshot_manifest(path, path.name, records, expected)["model.safetensors"]["sha256"] == expected
    with pytest.raises(ValueError, match="coverage"):
        verify_snapshot_manifest(path, path.name, {"model.safetensors": records["model.safetensors"]}, expected)
    (path / "config.json").write_text("[]")
    with pytest.raises(ValueError):
        verify_snapshot_manifest(path, path.name, records, expected)


def test_git_blob_identity_and_same_size_tokenizer_change(tmp_path):
    path = make_assets(tmp_path / ("b" * 40))
    expected = hashlib.sha256(b"fixture").hexdigest()
    records = {}
    for p in path.iterdir():
        data = p.read_bytes()
        if p.name.endswith(".json"):
            digest = hashlib.sha1(f"blob {len(data)}\0".encode() + data, usedforsecurity=False).hexdigest()
            records[p.name] = {"size": len(data), "algorithm": "git-blob-sha1", "digest": digest}
        else:
            records[p.name] = {"size": len(data), "algorithm": "sha256", "digest": expected}
    assert len(verify_snapshot_manifest(path, path.name, records, expected)) == 3
    (path / "tokenizer_config.json").write_text("{ }")
    with pytest.raises(ValueError, match="size mismatch"):
        verify_snapshot_manifest(path, path.name, records, expected)


def test_locked_snapshot_rejects_same_size_tokenizer_change(tmp_path):
    path = make_assets(tmp_path / ("c" * 40))
    (path / "tokenizer_config.json").write_text('{"a":1}')
    manifest = {p.name: {"size": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                for p in path.iterdir()}
    assert verify_locked_snapshot(path, path.name, manifest) == manifest
    (path / "tokenizer_config.json").write_text('{"a":2}')
    with pytest.raises(ValueError, match="digest mismatch"):
        verify_locked_snapshot(path, path.name, manifest)
    with pytest.raises(ValueError, match="manifest required"):
        verify_locked_snapshot(path, path.name, None)
