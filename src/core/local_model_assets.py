"""Validate operator-provisioned local model assets before Transformers load.

This rejects unexpected executable/configuration files and untrusted links.
It does NOT establish upstream authenticity: operators must independently
verify the pinned snapshot and protect the cache from writes during loading.
"""
import hashlib
import hmac
import json
from pathlib import Path
import re


_ALLOWED = frozenset(("config.json", "generation_config.json", "tokenizer.json",
                      "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
                      "vocab.json", "merges.txt", "sentencepiece.bpe.model", "spm.model", "tokenizer.model",
                      "model.safetensors.index.json", "chat_template.jinja"))
_WEIGHTS = re.compile(r"model(?:-\d{5}-of-\d{5})?\.safetensors")
_REVISION = re.compile(r"[0-9a-f]{40}")
_MAX_CONFIG_BYTES = 32 * 1024 * 1024
_MAX_WEIGHT_BYTES = 16 * 1024**3


def verified_local_assets(model_dir):
    """Accept plain trusted directories or standard HF snapshot-to-blob links.

    The model directory must be selected by trusted server code, never a query
    or an API caller. Local paths and file checks alone do not prevent TOCTOU.
    """
    path = Path(model_dir).resolve(strict=True)
    if not path.is_dir():
        raise ValueError("Local model directory required")
    blob_root = None
    if path.parent.name == "snapshots" and _REVISION.fullmatch(path.name):
        root = path.parent.parent / "blobs"
        if root.is_dir() and not root.is_symlink():
            blob_root = root.resolve(strict=True)
    files = {}
    for entry in path.iterdir():
        if len(files) >= 128:
            raise ValueError("Too many local model assets")
        if entry.name not in _ALLOWED and not _WEIGHTS.fullmatch(entry.name):
            raise ValueError("Unexpected local model asset")
        target = entry.resolve(strict=True)
        if entry.is_symlink():
            if blob_root is None or target.parent != blob_root:
                raise ValueError("Unexpected model asset link")
        elif target.parent != path:
            raise ValueError("Unexpected model asset location")
        if not target.is_file():
            raise ValueError("Invalid local model asset")
        limit = _MAX_WEIGHT_BYTES if _WEIGHTS.fullmatch(entry.name) else _MAX_CONFIG_BYTES
        if not 0 < target.stat().st_size <= limit:
            raise ValueError("Invalid model asset size")
        files[entry.name] = target
    if "config.json" not in files or "tokenizer_config.json" not in files:
        raise ValueError("Missing local model configuration")
    weights = {name for name in files if _WEIGHTS.fullmatch(name)}
    if not weights:
        raise ValueError("Safetensors weights required")
    for name in ("config.json", "tokenizer_config.json"):
        config = json.loads(files[name].read_text(encoding="utf-8"))
        if not isinstance(config, dict) or config.get("auto_map"):
            raise ValueError("Custom model or tokenizer code is not allowed")
    if "model.safetensors.index.json" in files:
        index = json.loads(files["model.safetensors.index.json"].read_text(encoding="utf-8"))
        mapping = index.get("weight_map")
        if (not isinstance(mapping, dict) or not mapping
                or any(not isinstance(name, str) or name not in weights for name in mapping.values())
                or set(mapping.values()) != weights):
            raise ValueError("Invalid safetensors index")
    elif weights != {"model.safetensors"}:
        raise ValueError("Missing safetensors shard index")
    return path


def verify_weight_digest(model_dir, expected):
    """Verify the exact published single-file weights before local loading."""
    if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ValueError("Invalid expected weight digest")
    path = verified_local_assets(model_dir)
    weight = path / "model.safetensors"
    if not weight.is_file() or (path / "model.safetensors.index.json").exists():
        raise ValueError("Expected single-file weights")
    with weight.open("rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    if not hmac.compare_digest(actual, expected):
        raise ValueError("Model weight digest mismatch")
    return actual


def verify_snapshot_manifest(model_dir, revision, records, expected_weight):
    """Match every local asset to trusted pinned-revision repository metadata.

    LFS objects use SHA256; ordinary Git blobs use Git's size-prefixed SHA1
    object identifier. Report SHA256 for every file for later offline pinning.
    Metadata is a trusted provisioning input, not a signature. The compiled
    expected weight SHA256 is independent of the remote metadata response.
    """
    path = verified_local_assets(model_dir)
    if not _REVISION.fullmatch(revision) or path.name != revision:
        raise ValueError("Snapshot revision mismatch")
    if not isinstance(records, dict) or set(records) != {p.name for p in path.iterdir()}:
        raise ValueError("Snapshot asset coverage mismatch")
    if not re.fullmatch(r"[0-9a-f]{64}", expected_weight):
        raise ValueError("Invalid pinned weight digest")
    result = {}
    for name, record in sorted(records.items()):
        size = record.get("size")
        if type(size) is not int or size <= 0 or (path / name).stat().st_size != size:
            raise ValueError("Snapshot asset size mismatch")
        algorithm, expected = record.get("algorithm"), record.get("digest")
        if algorithm == "sha256":
            pattern = r"[0-9a-f]{64}"
            git = None
        elif algorithm == "git-blob-sha1" and not _WEIGHTS.fullmatch(name):
            pattern = r"[0-9a-f]{40}"
            # Git object identity, not a modern cryptographic trust anchor.
            git = hashlib.sha1(f"blob {size}\0".encode(), usedforsecurity=False)
        else:
            raise ValueError("Unsupported snapshot digest")
        if not isinstance(expected, str) or not re.fullmatch(pattern, expected):
            raise ValueError("Malformed snapshot digest")
        digest = hashlib.sha256()
        with (path / name).open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
                if git is not None:
                    git.update(chunk)
        actual = digest.hexdigest()
        identity = git.hexdigest() if git is not None else actual
        if not hmac.compare_digest(identity, expected):
            raise ValueError("Snapshot asset digest mismatch")
        result[name] = {"size": size, "sha256": actual}
    if not hmac.compare_digest(result.get("model.safetensors", {}).get("sha256", ""), expected_weight):
        raise ValueError("Pinned weight digest mismatch")
    return result


def verify_locked_snapshot(model_dir, revision, manifest):
    """Verify complete inventory against a trusted offline SHA256 lock."""
    if not isinstance(manifest, dict) or "model.safetensors" not in manifest:
        raise ValueError("Trusted single-file model manifest required")
    if any(not isinstance(record, dict) or set(record) != {"size", "sha256"}
           for record in manifest.values()):
        raise ValueError("Invalid locked asset manifest")
    records = {name: {"size": record["size"], "algorithm": "sha256",
                      "digest": record["sha256"]} for name, record in manifest.items()}
    return verify_snapshot_manifest(model_dir, revision, records,
                                    manifest["model.safetensors"]["sha256"])
