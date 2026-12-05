"""Trusted historical artifact discovery and budgeted diagnostic planning.

No historical evidence is a new acceptance result. Standard CI is unchanged.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
import time
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
import zipfile

# Request envelopes select the variant/budget but do not change benchmark inputs.
DOCS = {"docs/actions-cost-control.md", "docs/benchmark-result-cache.md",
        ".github/benchmark-requests/r03-v43.txt", ".github/benchmark-requests/selective.json"}
OWNERS = {"Taitv01", "thaivantaitai-collab"}
REPOS = {"TaiAI-Labs/TaiTTS": 1475740905, "TaiAI-Labs/rag-framework-2026": 1255704662}
RAG = "TaiAI-Labs/rag-framework-2026"
TAI = "TaiAI-Labs/TaiTTS"
SHA = re.compile(r"[a-f0-9]{40}")
HEX = re.compile(r"[a-f0-9]{64}")
LIMIT = 8 * 1024 * 1024
MAX_AGE = 14 * 86400


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], stderr=subprocess.DEVNULL)


def tree(root, ref):
    if not SHA.fullmatch(ref):
        raise ValueError("exact commit required")
    rows = {}
    for row in git(root, "ls-tree", "-r", "-z", ref).split(b"\0"):
        if row:
            meta, path = row.split(b"\t", 1)
            rows[os.fsdecode(path)] = meta.decode("ascii")
    return rows


def fingerprint(root, ref):
    return digest(canonical({k: v for k, v in tree(root, ref).items() if k not in DOCS}))


def select(repo, changed, scope, budget):
    """Return an atomic group plan; never run half of an A/B pair."""
    if repo not in REPOS or type(budget) is not int or budget < 0:
        raise ValueError("unknown repo or invalid budget")
    groups = {"r03": 330} if repo == TAI else {"retrieval": 120, "sustained": 120}
    if scope not in {"full", "auto", *groups}:
        raise ValueError("unsupported scope")
    relevant = None if changed is None else set(changed) - DOCS
    # mixed_read_write imports retrieval_load: retrieval changes affect BOTH.
    if scope == "auto":
        if relevant == set():
            requested = []
        elif repo == RAG and relevant == {"scripts/benchmark_mixed_read_write.py"}:
            requested = ["sustained"]
        else:
            requested = list(groups)
    else:
        requested = list(groups) if scope == "full" else [scope]
    cost = sum(groups[g] for g in requested)
    if cost > budget:
        decision, scheduled = "deferred_budget", []
    elif not requested:
        decision, scheduled = "no_input_change", []
    else:
        decision, scheduled = "selected", requested
    matrix = ([{"workload": g, "transport": t} for g in scheduled for t in ("default", "no_keepalive")]
              if repo == RAG else [{"workload": g} for g in scheduled])
    return {"decision": decision, "requested": requested, "scheduled": scheduled,
            "matrix": {"include": matrix}, "requested_max_job_minutes": cost,
            "scheduled_max_job_minutes": sum(groups[g] for g in scheduled),
            "budget_job_minutes": budget, "scope": scope, "acceptance_granted": False}


def changes(root, base, head):
    try:
        old, new = tree(root, base), tree(root, head)
        git(root, "merge-base", "--is-ancestor", base, head)
        return sorted(k for k in old.keys() | new.keys() if old.get(k) != new.get(k))
    except (ValueError, subprocess.CalledProcessError):
        return None


def specs(repo):
    if repo == TAI:
        return [("r03-evidence-cache", "r03-v43-focused-review", "r03-focused-diagnostic",
                 "r03-v43-focused-review.yml", "report.json")]
    if repo == RAG:
        return [(f"qdrant-evidence-cache-{w}-{t}", "qdrant-transport-ab", f"{w}-{t}",
                 "qdrant-transport-ab.yml", "transport-result.json")
                for w in ("retrieval", "sustained") for t in ("default", "no_keepalive")]
    raise ValueError("unknown repo")


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class GitHub:
    def __init__(self, repo, token):
        if repo not in REPOS or not token:
            raise ValueError("trusted repository and read token required")
        self.repo = repo
        self.token = token
        self.opener = build_opener(NoRedirect())

    def request(self, url, auth):
        headers = {"Accept": "application/vnd.github+json", "User-Agent": "benchmark-evidence-v2"}
        if auth:
            headers["Authorization"] = "Bearer " + self.token
            headers["X-GitHub-Api-Version"] = "2022-11-28"
        return self.opener.open(Request(url, headers=headers), timeout=10)

    def api(self, path):
        with self.request("https://api.github.com/repos/" + self.repo + path, True) as response:
            data = response.read(LIMIT + 1)
        if len(data) > LIMIT:
            raise ValueError("API response too large")
        return json.loads(data)

    def archive(self, artifact_id):
        url = f"https://api.github.com/repos/{self.repo}/actions/artifacts/{artifact_id}/zip"
        try:
            with self.request(url, True) as response:
                return response.read(LIMIT + 1)
        except HTTPError as error:
            if error.code not in {301, 302, 303, 307, 308}:
                raise
            url = error.headers.get("Location", "")
            error.close()
        parsed = urlsplit(url)
        host = parsed.hostname or ""
        allowed = (".blob.core.windows.net", ".actions.githubusercontent.com",
                   ".githubusercontent.com", ".github.com")
        if (parsed.scheme != "https" or not host.endswith(allowed) or parsed.username
                or parsed.password or parsed.port not in (None, 443)):
            raise ValueError("untrusted archive redirect")
        # Signed download URL never receives the GitHub token; no subsequent redirects.
        with self.request(url, False) as response:
            return response.read(LIMIT + 1)


def trusted_run(run, repo, run_id, workflow):
    rid = REPOS[repo]
    return (run.get("id") == run_id and run.get("status") == "completed"
            and run.get("conclusion") == "success" and run.get("run_attempt") == 1
            and run.get("event") in {"push", "workflow_dispatch"}
            and run.get("repository", {}).get("id") == rid
            and run.get("head_repository", {}).get("id") == rid
            and run.get("actor", {}).get("login") in OWNERS
            and run.get("triggering_actor", {}).get("login") in OWNERS
            and run.get("path", "").split("@", 1)[0] in ({".github/workflows/" + workflow}
                | ({".github/workflows/selective-qdrant-diagnostics.yml"} if repo == RAG else set()))
            and bool(SHA.fullmatch(run.get("head_sha", ""))))


def verify_archive(data, artifact, run, spec, current_fp, source_fp, now):
    name, benchmark, variant, _, report = spec
    if (len(data) > LIMIT or artifact.get("digest") != "sha256:" + digest(data)
            or artifact.get("name") != name or artifact.get("expired") is not False):
        raise ValueError("archive metadata/digest mismatch")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        infos = archive.infolist()
        if len(infos) > 4 or sum(i.file_size for i in infos) > LIMIT:
            raise ValueError("archive limit exceeded")
        entries = {}
        for info in infos:
            p = PurePosixPath(info.filename)
            if (p.is_absolute() or ".." in p.parts or "\\" in info.filename
                    or stat.S_ISLNK(info.external_attr >> 16)):
                raise ValueError("unsafe archive path")
            if info.is_dir():
                continue
            if len(p.parts) != 2 or info.filename in entries:
                raise ValueError("unexpected archive layout")
            entries[info.filename] = archive.read(info)
    manifests = [p for p in entries if p.endswith("/manifest.json")]
    if len(manifests) != 1:
        raise ValueError("manifest count")
    m = json.loads(entries[manifests[0]])
    ident = m["identity"]
    key = digest(canonical(ident))
    if (not HEX.fullmatch(key) or manifests[0] != key + "/manifest.json"
            or m["key"] != key or ident["schema"] != 1
            or ident["purpose"] != "historical_evidence_only"
            or ident["benchmark"] != benchmark or ident["context"]["variant"] != variant
            or ident["fingerprint"] != current_fp or source_fp != current_fp
            or m["source_commit"] != run["head_sha"] or m["source_run_id"] != str(run["id"])
            or m["acceptance_granted"] is not False
            or type(m["created_epoch"]) is not int or not 0 <= now - m["created_epoch"] <= MAX_AGE):
        raise ValueError("identity/provenance mismatch")
    path = key + "/" + report
    if (set(entries) != {manifests[0], path} or set(m["reports"]) != {report}
            or m["reports"][report] != digest(entries[path])):
        raise ValueError("report digest mismatch")
    parsed = json.loads(entries[path])
    if not isinstance(parsed, dict) or (benchmark.startswith("r03") and parsed.get("status") != "complete"):
        raise ValueError("invalid report")
    return {"status": "historical_hit", "artifact_id": artifact["id"], "source_run_id": run["id"],
            "source_commit": run["head_sha"], "key": key, "acceptance_granted": False,
            "current_environment_verified": False}


def discover(api, root, repo, head, spec, pages=2, candidates=4):
    """Bounded read-only lookup; errors are misses, never permission to skip."""
    name, _, variant, workflow, _ = spec
    try:
        fp = fingerprint(root, head)
        seen = 0
        for page in range(1, pages + 1):
            q = urlencode({"name": name, "per_page": 30, "page": page})
            rows = api.api("/actions/artifacts?" + q)["artifacts"]
            for a in rows:
                if (a.get("name") != name or a.get("expired") is not False
                        or type(a.get("size_in_bytes")) is not int or not 0 < a["size_in_bytes"] <= LIMIT
                        or type(a.get("id")) is not int or a["id"] <= 0):
                    continue
                run_id = (a.get("workflow_run") or {}).get("id")
                if type(run_id) is not int or run_id <= 0:
                    continue
                if seen >= candidates:
                    break
                seen += 1
                try:
                    run = api.api(f"/actions/runs/{run_id}")
                    if not trusted_run(run, repo, run_id, workflow):
                        continue
                    source_fp = fingerprint(root, run["head_sha"])
                    if source_fp != fp:
                        continue
                    hit = verify_archive(api.archive(a["id"]), a, run, spec, fp, source_fp, int(time.time()))
                    return {"variant": variant, **hit}
                except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError,
                        subprocess.CalledProcessError, zipfile.BadZipFile):
                    continue
            if seen >= candidates or len(rows) < 30:
                break
    except (OSError, ValueError, TypeError, KeyError, AttributeError, subprocess.CalledProcessError):
        pass
    return {"variant": variant, "status": "miss_or_unavailable", "acceptance_granted": False}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--repo", required=True, choices=REPOS)
    p.add_argument("--base", default="")
    p.add_argument("--head", required=True)
    p.add_argument("--scope", default="full")
    p.add_argument("--budget", type=int, default=0)
    p.add_argument("--request", type=Path, help="Explicit diagnostic request JSON")
    p.add_argument("--discover", action="store_true")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if a.request:
        req = json.loads(a.request.read_bytes())
        if (not isinstance(req, dict) or set(req) != {"request_id", "scope", "base_sha", "budget_job_minutes"}
                or not isinstance(req["request_id"], str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", req["request_id"])
                or not isinstance(req["base_sha"], str) or not isinstance(req["scope"], str)
                or type(req["budget_job_minutes"]) is not int):
            raise ValueError("invalid diagnostic request")
        a.base, a.scope, a.budget = req["base_sha"], req["scope"], req["budget_job_minutes"]
    if not 0 <= a.budget <= (330 if a.repo == TAI else 240):
        raise ValueError("budget exceeds pilot ceiling")
    changed = changes(a.root, a.base, a.head)
    result = select(a.repo, changed, a.scope, a.budget)
    result.update(head=a.head, base=a.base, changed=changed)
    if a.discover:
        token = os.environ.get("GH_TOKEN", "")
        result["evidence"] = ([discover(GitHub(a.repo, token), a.root, a.repo, a.head, spec)
                               for spec in specs(a.repo)] if token else
                              [{"status": "token_unavailable", "acceptance_granted": False}])
    output = json.dumps(result, sort_keys=True)
    if a.output:
        a.output.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
