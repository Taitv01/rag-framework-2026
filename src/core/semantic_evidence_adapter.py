"""Calibrated local cross-encoder evidence selection, not free-form generation.

Only exact retrieved sentences can be returned. Calibration constrains false
positives on a separate authored development set, not on acceptance labels.
Relevance scores are not entailment or calibrated probabilities.
"""
import math
from pathlib import Path
import re
import threading
import time
from types import MappingProxyType

from src.core.integrated_router import GenerationOutput, NotDispatched
from src.core.intelligent_router import classify_intent
from src.core.local_sentence_adapter import sentence_choices

MODEL = "BAAI/bge-reranker-v2-m3"
REVISION = "4fbe71308d6800b0dc717b8c148c8d399deb909d"
DECODER = "calibrated_cross_encoder_v1"
PROFILE = "local-reranker"
MAX_AGGREGATE_TOKENS = 16384
MAX_PAIR_TOKENS = 512
MAX_CANDIDATES = 26
MAX_BATCH = 4
ROUTES = ("short", "lexical", "balanced", "compare")

# Entire-query structured identifiers only. No fixture IDs or domain rules.
IDENTIFIER = re.compile(r"[A-Za-z]{1,12}[-_/]\d{1,16}(?:[-_/][A-Za-z0-9]{1,12})?")
COMPARE = re.compile(r"^\s*(?:hãy\s+)?so sánh\s+(.+?)\s+(?:và|với)\s+(.+?)\s*[.?]?\s*$", re.I)


def query_parts(query):
    intent = classify_intent(query)
    stripped = query.strip()
    if intent.task == "compare":
        match = COMPARE.fullmatch(stripped)
        if match and all(part.strip() for part in match.groups()):
            return "compare", tuple(part.strip() for part in match.groups())
        # Unsupported comparison shape must not be answered as simple lookup.
        return "compare", ()
    if IDENTIFIER.fullmatch(stripped):
        return "lexical", (stripped,)
    return ("short" if len(stripped.split()) <= 3 else "balanced"), (stripped,)


def calibrate(rows, scores):
    """Use a conservative negative ceiling plus fixed margin per query type.

    A development set is intentionally separate from the benchmark corpus.
    Report development recall; do not optimize on acceptance cases.
    """
    if len(rows) != len(scores) or any(not math.isfinite(s) for s in scores):
        raise ValueError("Invalid calibration scores")
    thresholds, metrics = {}, {}
    for route in ROUTES:
        positive = [s for row, s in zip(rows, scores) if row["route"] == route and row["relevant"] is True]
        negative = [s for row, s in zip(rows, scores) if row["route"] == route and row["relevant"] is False]
        if len(positive) < 2 or len(negative) < 2:
            raise ValueError("Insufficient independent development examples")
        threshold = max(negative) + 0.25
        thresholds[route] = threshold
        metrics[route] = {"threshold": threshold, "positive_scores": positive,
                          "negative_scores": negative, "dev_recall": sum(s >= threshold for s in positive) / len(positive)}
    return thresholds, metrics


def select_sentences(route, parts, choices, sources, scores, threshold):
    """Select only independently qualifying evidence, distinct docs for compare."""
    if route not in ROUTES or not math.isfinite(threshold):
        raise ValueError("Invalid selection policy")
    if not parts:
        return ()
    if len(scores) != len(parts) or any(set(row) != set(choices) for row in scores):
        raise ValueError("Invalid score coverage")
    if any(not math.isfinite(s) for row in scores for s in row.values()):
        raise ValueError("Invalid relevance score")
    if set(sources) != set(choices):
        raise ValueError("Invalid provenance")
    eligible = []
    for part, row in zip(parts, scores):
        keys = [key for key in choices if row[key] >= threshold]
        if route == "lexical":
            # Exact identifier boundaries, never an approximate ID match.
            pattern = r"(?<![\w/-])" + re.escape(part) + r"(?![\w/-])"
            keys = [key for key in keys if re.search(pattern, choices[key][1], re.I)]
        eligible.append(sorted(keys, key=lambda key: (-row[key], key)))
    if route != "compare":
        return (eligible[0][0],) if eligible[0] else ()
    if len(eligible) != 2:
        return ()
    pairs = [(a, b) for a in eligible[0] for b in eligible[1] if sources[a] != sources[b]]
    if not pairs:
        return ()
    # Maximize the weaker side first, then overall score, deterministic tie break.
    return min(pairs, key=lambda pair: (-min(scores[0][pair[0]], scores[1][pair[1]]),
                                        -scores[0][pair[0]] - scores[1][pair[1]], pair))


class SemanticEvidenceAdapter:
    """Single dispatch with bounded pair scoring on CPU FP32.

    Local weights only, no remote code, no network inference. Token accounting
    includes every encoded pair and one decision unit per scored pair.
    Cooperative deadline checks between batches, not hard process cancellation.
    """

    def __init__(self, model_dir, profile_id, calibration_rows):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        path = Path(model_dir).resolve(strict=True)
        self.profile_id = profile_id
        self.tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(path), local_files_only=True, trust_remote_code=False, use_safetensors=True,
            torch_dtype=torch.float32).eval()
        if self.model.config.num_labels != 1:
            raise ValueError("Expected single relevance logit")
        self._lock = threading.Lock()
        self.last_diagnostics = None
        pairs = [(row["query"], row["sentence"]) for row in calibration_rows]
        encoded, _ = self._encode_pairs(pairs)
        scores = self._score(encoded, time.monotonic_ns() + 180_000_000_000)
        thresholds, self.calibration = calibrate(calibration_rows, scores)
        self._thresholds = MappingProxyType(thresholds)

    def _encode_pairs(self, pairs):
        if not 1 <= len(pairs) <= MAX_CANDIDATES * 2:
            raise ValueError("Invalid pair count")
        encoded, total = [], 0
        for query, sentence in pairs:
            item = self.tokenizer(query, sentence, truncation=False, add_special_tokens=True)
            count = len(item["input_ids"])
            if not 1 <= count <= MAX_PAIR_TOKENS:
                raise ValueError("Pair exceeds token limit")
            encoded.append(item)
            total += count
        if total + len(pairs) > MAX_AGGREGATE_TOKENS:
            raise ValueError("Aggregate pair budget exceeded")
        return encoded, total

    def _score(self, encoded, deadline, progress=None):
        import torch

        values = []
        with torch.inference_mode():
            for i in range(0, len(encoded), MAX_BATCH):
                if time.monotonic_ns() >= deadline:
                    raise TimeoutError()
                batch = self.tokenizer.pad(encoded[i:i + MAX_BATCH], padding=True, return_tensors="pt")
                logits = self.model(**batch, return_dict=True).logits
                if logits.ndim != 2 or logits.shape != (len(encoded[i:i + MAX_BATCH]), 1):
                    raise ValueError("Unexpected classifier output")
                scores = logits[:, 0].float().tolist()
                if any(not math.isfinite(s) for s in scores):
                    raise ValueError("Invalid relevance logit")
                values.extend(scores)
                if progress is not None:
                    progress(len(values))
        if time.monotonic_ns() >= deadline:
            raise TimeoutError()
        return values

    def _prepare(self, payload):
        route, parts = query_parts(payload.question)
        choices = sentence_choices(payload)
        if len(choices) > MAX_CANDIDATES:
            raise ValueError("Too many candidate sentences")
        by_id = {e.citation_id: (e.namespace, e.logical_key) for e in payload.evidence}
        sources = {key: by_id[cid] for key, (cid, _) in choices.items()}
        if not parts or not choices:
            return route, parts, choices, sources, [], 1
        encoded, total = self._encode_pairs([(part, text) for part in parts for _, text in choices.values()])
        return route, parts, choices, sources, encoded, total

    def token_bound(self, payload):
        return self._prepare(payload)[-1]

    def __call__(self, payload, permit):
        if permit.profile_id != self.profile_id:
            raise ValueError("Adapter identity mismatch")
        deadline = time.monotonic_ns() + permit.timeout_ms * 1_000_000
        if not self._lock.acquire(blocking=False):
            raise NotDispatched("Local model busy")
        try:
            self.last_diagnostics = None
            route, parts, choices, sources, encoded, total = self._prepare(payload)
            if total > permit.input_tokens or max(1, len(encoded)) > permit.max_output_tokens:
                raise ValueError("Pair budget exceeds permit")
            if not encoded:
                # Unsupported shape/empty sentence set: no fabricated evidence.
                return GenerationOutput("", (), total, 1, abstained=True)
            self.last_diagnostics = {"route": route, "pairs": len(encoded), "completed_pairs": 0,
                                     "threshold": self._thresholds[route], "completed": False}
            def progress(count):
                self.last_diagnostics["completed_pairs"] = count
            values = self._score(encoded, deadline, progress)
            width = len(choices)
            rows = [dict(zip(choices, values[i:i + width])) for i in range(0, len(values), width)]
            selected = select_sentences(route, parts, choices, sources, rows, self._thresholds[route])
            self.last_diagnostics.update(completed=True, scores=rows, selected=list(selected))
            if not selected:
                return GenerationOutput("", (), total, len(encoded), abstained=True)
            evidence = [choices[key] for key in selected]
            citations = tuple(dict.fromkeys(cid for cid, _ in evidence))
            answer = "\n".join(f"{text} [{cid}]" for cid, text in evidence)
            return GenerationOutput(answer, citations, total, len(encoded))
        finally:
            self._lock.release()
