"""Conservative, content-addressed benchmark evidence cache (not an acceptance gate)."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time

SCHEMA = 1
NON_INPUTS = frozenset({"docs/actions-cost-control.md", "docs/benchmark-result-cache.md",
                        ".github/benchmark-requests/r03-v43.txt", ".github/benchmark-requests/selective.json"})
SHA = re.compile(r"[0-9a-f]{40}")
HEX = re.compile(r"[0-9a-f]{64}")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Not a regular file: {path}")
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], stderr=subprocess.DEVNULL)


def tree(root, ref):
    if not SHA.fullmatch(ref):
        raise ValueError("An exact 40-character commit SHA is required")
    result = {}
    for row in git(root, "ls-tree", "-r", "-z", ref).split(b"\0"):
        if row:
            meta, path = row.split(b"\t", 1)
            result[os.fsdecode(path)] = meta.decode("ascii")
    return result


def fingerprint(root, ref):
    return digest(canonical({k: v for k, v in tree(root, ref).items() if k not in NON_INPUTS}))


def plan(root, base, head):
    try:
        old, new = tree(root, base), tree(root, head)
    except (ValueError, subprocess.CalledProcessError):
        return {"decision": "run_or_review", "reason": "missing_or_invalid_commit", "changed": []}
    changed = sorted(k for k in old.keys() | new.keys() if old.get(k) != new.get(k))
    relevant = [k for k in changed if k not in NON_INPUTS]
    groups = set()
    for path in relevant:
        prefix = path.split("/", 1)[0]
        groups.add({"src": "source", "scripts": "source", "tests": "tests", "evals": "data",
                    "benchmarks": "data", "dataset": "data", "Voice": "data", "models": "model",
                    "config": "config", ".github": "workflow"}.get(prefix, "unknown_or_shared"))
    return {"decision": "run_or_review" if relevant else "lookup_prior_evidence",
            "reason": "input_change" if relevant else "no_input_change", "changed": changed,
            "relevant": relevant, "groups": sorted(groups), "head": head, "base": base,
            "input_fingerprint": fingerprint(root, head), "acceptance_granted": False}


def context(variant, inputs):
    # Hash package inventory without exposing package URLs or environment secrets.
    freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze", "--all"])
    return {"variant": variant, "python": sys.version, "platform": platform.platform(),
            "machine": platform.machine(), "processor": platform.processor(),
            "image_version": os.environ.get("ImageVersion", "unknown"),
            "runner_environment": os.environ.get("RUNNER_ENVIRONMENT", "unknown"),
            "packages_sha256": digest(b"\n".join(sorted(freeze.splitlines()))),
            "inputs": {str(p): file_hash(p) for p in inputs}}


def identity(root, ref, benchmark, provenance):
    return {"schema": SCHEMA, "benchmark": benchmark, "fingerprint": fingerprint(root, ref),
            "context": provenance, "purpose": "historical_evidence_only"}


def record(cache, ident, ref, run_id, reports):
    if not re.fullmatch(r"[0-9]+", run_id) or not reports:
        raise ValueError("A numeric source run ID and at least one report are required")
    key = digest(canonical(ident))
    cache.mkdir(parents=True, exist_ok=True)
    dest = cache / key
    if dest.exists() or dest.is_symlink():
        raise ValueError("Immutable cache key already exists; verify it or use a fresh store")
    with tempfile.TemporaryDirectory(dir=cache) as work:
        stage = Path(work) / "entry"
        stage.mkdir()
        hashes = {}
        for path in reports:
            name = path.name
            if name == "manifest.json" or name in hashes:
                raise ValueError("Duplicate or reserved report filename")
            hashes[name] = file_hash(path)
            shutil.copyfile(path, stage / name)
            if file_hash(stage / name) != hashes[name]:
                raise ValueError("Report changed while recording")
        manifest = {"identity": ident, "key": key, "source_commit": ref, "source_run_id": run_id,
                    "created_epoch": int(time.time()), "reports": hashes, "acceptance_granted": False}
        (stage / "manifest.json").write_bytes(canonical(manifest))
        stage.rename(dest)
    return {"status": "recorded", "key": key, "path": str(dest), "acceptance_granted": False}


def lookup(cache, ident, max_age_days=14):
    key = digest(canonical(ident))
    dest = cache / key
    try:
        if dest.is_symlink() or not dest.is_dir():
            raise ValueError("entry_missing")
        path = dest / "manifest.json"
        if path.is_symlink():
            raise ValueError("manifest_symlink")
        m = json.loads(path.read_bytes())
        if m["identity"] != ident or m["key"] != key or m["acceptance_granted"] is not False:
            raise ValueError("identity_mismatch")
        if not SHA.fullmatch(m["source_commit"]) or not re.fullmatch(r"[0-9]+", m["source_run_id"]):
            raise ValueError("source_missing")
        age = time.time() - m["created_epoch"]
        if not 0 <= age <= max_age_days * 86400:
            raise ValueError("expired_or_future")
        hashes = m["reports"]
        if not isinstance(hashes, dict) or not hashes or set(p.name for p in dest.iterdir()) != set(hashes) | {"manifest.json"}:
            raise ValueError("report_set_mismatch")
        for name, expected in hashes.items():
            if Path(name).name != name or name in {".", "..", "manifest.json"} or not HEX.fullmatch(expected):
                raise ValueError("invalid_report_entry")
            if file_hash(dest / name) != expected:
                raise ValueError("report_digest_mismatch")
        return {"status": "hit", "key": key, "source_commit": m["source_commit"],
                "source_run_id": m["source_run_id"], "path": str(dest), "acceptance_granted": False}
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
        return {"status": "miss", "key": key, "reason": type(exc).__name__, "acceptance_granted": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--base", required=True)
    p.add_argument("--head", required=True)
    p = sub.add_parser("context")
    p.add_argument("--variant", required=True)
    p.add_argument("--input", type=Path, action="append", default=[])
    for command in ("record", "lookup"):
        p = sub.add_parser(command)
        p.add_argument("--cache", type=Path, required=True)
        p.add_argument("--commit", required=True)
        p.add_argument("--benchmark", required=True)
        p.add_argument("--context", type=Path, required=True)
        if command == "record":
            p.add_argument("--run-id", required=True)
            p.add_argument("--report", type=Path, action="append", required=True)
    a = parser.parse_args()
    if a.command == "plan":
        result = plan(a.root, a.base, a.head)
    elif a.command == "context":
        result = context(a.variant, a.input)
    else:
        ident = identity(a.root, a.commit, a.benchmark, json.loads(a.context.read_bytes()))
        if a.command == "record":
            if git(a.root, "rev-parse", "HEAD").decode().strip() != a.commit:
                raise ValueError("Record requires the checked-out source commit")
            subprocess.check_call(["git", "-C", str(a.root), "diff", "--quiet", "HEAD", "--"])
            result = record(a.cache, ident, a.commit, a.run_id, a.report)
        else:
            result = lookup(a.cache, ident)
    print(json.dumps(result, sort_keys=True))
    return 3 if result.get("status") == "miss" else 0


if __name__ == "__main__":
    sys.exit(main())
