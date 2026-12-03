"""Run the separately pinned NLI model against authored Vietnamese pairs in CI."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import time

from src.core.local_model_assets import verify_snapshot_manifest
from src.core.nli_evidence_pilot import LABELS, evaluate

MODEL = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
REVISION = "704310ca0bb8eb15bca150fc1e11083cd423dd02"
PINS = {
    "model.safetensors": "65af59b1ff4450b09ecbf13ca35c840dbf038b26ff8e10e5ea89ca724828ed1e",
    "spm.model": "13c8d666d62a7bc4ac8f040aab68e942c861f93303156cc28f5c7e885d86d6e3",
    "tokenizer.json": "3aca3ce69a0a35aeb144a52c4f1d41c4246b8785f8f398315cc8fb6b24057810",
}
FILES = frozenset(PINS) | {"config.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json"}
FIXTURE = Path("evals/nli_vi_pilot_v1/pairs.jsonl")


def upstream_records(info):
    if info.sha != REVISION:
        raise ValueError("Unexpected model revision")
    records = {}
    for sibling in info.siblings:
        name = sibling.rfilename
        if name not in FILES:
            continue
        if sibling.lfs is not None:
            algorithm, digest = "sha256", sibling.lfs.sha256
        else:
            algorithm, digest = "git-blob-sha1", sibling.blob_id
        if name in PINS and (algorithm != "sha256" or digest != PINS[name]):
            raise ValueError("Published pin mismatch")
        records[name] = {"size": sibling.size, "algorithm": algorithm, "digest": digest}
    if set(records) != FILES:
        raise ValueError("Incomplete upstream asset metadata")
    return records


def run(report):
    if os.environ.get("GITHUB_ACTIONS") != "true" or os.environ.get("RAG_NLI_PILOT_ISOLATED") != "1":
        raise RuntimeError("Pilot must run in isolated CI")
    import torch
    from huggingface_hub import HfApi, snapshot_download
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    data = FIXTURE.read_bytes()
    cases = [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]
    report["fixture_sha256"] = hashlib.sha256(data).hexdigest()
    start = time.perf_counter()
    info = HfApi().model_info(MODEL, revision=REVISION, files_metadata=True, token=False)
    records = upstream_records(info)
    path = snapshot_download(MODEL, revision=REVISION, allow_patterns=sorted(FILES), token=False)
    report["asset_manifest"] = verify_snapshot_manifest(path, REVISION, records, PINS["model.safetensors"])
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True,
                                               trust_remote_code=False, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        path, local_files_only=True, trust_remote_code=False,
        use_safetensors=True, torch_dtype=torch.float32).eval()
    if model.config.model_type != "deberta-v2" or model.config.num_labels != 3:
        raise ValueError("Unexpected model architecture")
    if tuple(model.config.id2label[i].casefold() for i in range(3)) != LABELS:
        raise ValueError("Unexpected NLI labels")
    report["init_seconds"] = time.perf_counter() - start
    predictions, latency = [], []
    with torch.inference_mode():
        for case in cases:
            start = time.perf_counter()
            inputs = tokenizer(case["premise"], case["hypothesis"], return_tensors="pt", truncation=False)
            if not 1 <= inputs["input_ids"].shape[-1] <= 512:
                raise ValueError("Pair exceeds token bound")
            logits = model(**inputs, return_dict=True).logits
            if tuple(logits.shape) != (1, 3):
                raise ValueError("Unexpected logit shape")
            predictions.append(logits[0].float().tolist())
            latency.append((time.perf_counter() - start) * 1000)
    report.update(evaluate(cases, predictions))
    report["latency_p95_ms"] = sorted(latency)[max(0, (95 * len(latency) + 99) // 100 - 1)]
    report["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    report["complete"] = True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = {"model": MODEL, "revision": REVISION, "complete": False, "passed": False,
              "scope": "isolated_authored_vi_nli_pairs"}
    try:
        run(report)
    finally:
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
