"""Calibrated local cross-encoder evidence selection, not free-form generation.

Only exact retrieved sentences can be returned. Calibration constrains false
positives on a separate authored development set, not on acceptance labels.
Relevance scores are not entailment or calibrated probabilities.
"""
import math
import re
import threading
import time
from types import MappingProxyType

from src.core.integrated_router import GenerationOutput, NotDispatched
from src.core.intelligent_router import classify_intent
from src.core.local_sentence_adapter import sentence_choices
from src.core.local_model_assets import verified_local_assets, verify_locked_snapshot
from src.core.pinned_model_manifests import pinned_manifest

MODEL = "BAAI/bge-reranker-v2-m3"
REVISION = "4fbe71308d6800b0dc717b8c148c8d399deb909d"
DECODER = "calibrated_cross_encoder_v1"
EXPERIMENTAL_DECODER = "calibrated_cross_encoder_v2"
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



# General Vietnamese question-to-search transformations. No corpus-specific
# synonyms, values, document IDs or acceptance labels.
QUESTION_REWRITES = (
    (r"\bbao nhiêu phần trăm\b", "tỷ lệ phần trăm"),
    (r"\bbao nhiêu\s*%", "tỷ lệ phần trăm"),
    (r"\bbao lâu\b", "thời gian"),
    (r"\bkhi nào\b", "thời điểm"),
    (r"\bthứ mấy\b", "ngày trong tuần"),
    (r"\bbao nhiêu\b", "số lượng"),
)
TIME_VALUE = re.compile(
    r"\b(?:\d+(?:[.,]\d+)?\s*(?:giây|phút|giờ|ngày|tuần|tháng|quý|năm)"
    r"|thứ\s+(?:hai|ba|tư|năm|sáu|bảy|[2-7])|chủ nhật"
    r"|(?:mỗi|hàng|hằng)\s+(?:ngày|tuần|tháng|quý|năm)|"
    r"(?:đầu|cuối)\s+(?:ngày|tuần|tháng|quý|năm))\b", re.I)


def rewrite_balanced(query):
    rewritten = query.strip().rstrip("?.")
    for pattern, replacement in QUESTION_REWRITES:
        rewritten = re.sub(pattern, replacement, rewritten, flags=re.I)
    # Remove empty interrogative connectors, preserve content-bearing words.
    rewritten = re.sub(r"\s+là\s*$", "", rewritten, flags=re.I)
    return " ".join(rewritten.split())


def requested_value_matches(query, sentence):
    """A necessary answer-type check, never sufficient proof of relevance."""
    q = query.casefold()
    if re.search(r"bao nhiêu\s*(?:phần trăm|%)|tỷ lệ phần trăm", q):
        return bool(re.search(r"\d+(?:[.,]\d+)?\s*(?:%|phần trăm)", sentence, re.I))
    if re.search(r"\b(?:bao lâu|khi nào|tần suất|thứ mấy|mấy giờ)\b", q):
        return bool(TIME_VALUE.search(sentence))
    if re.search(r"\bbao nhiêu\b", q):
        return bool(re.search(r"\d", sentence))
    # No relaxed fallback for non-value or unsupported question types.
    return False


def select_balanced_fallback(query, choices, original, rewritten, threshold):
    if not choices:
        return ()
    if (set(original) != set(choices) or set(rewritten) != set(choices)
            or not math.isfinite(threshold)
            or any(not math.isfinite(s) for row in (original, rewritten) for s in row.values())):
        raise ValueError("Invalid fallback scores")
    # Agreement of the best candidate in both independently worded views,
    # plus a development-calibrated absolute score and answer-type check.
    first = min(choices, key=lambda key: (-original[key], key))
    second = min(choices, key=lambda key: (-rewritten[key], key))
    if (first == second and rewritten[second] >= threshold
            and requested_value_matches(query, choices[second][1])):
        return (second,)
    return ()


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

    def __init__(self, model_dir, profile_id, calibration_rows, rewrite_rows=None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        path = verified_local_assets(model_dir)
        if path.name != REVISION:
            raise ValueError("Expected pinned reranker snapshot directory")
        self.asset_manifest = verify_locked_snapshot(path, REVISION, pinned_manifest("reranker"))
        self.profile_id = profile_id
        self.tokenizer = AutoTokenizer.from_pretrained(str(path), revision="4fbe71308d6800b0dc717b8c148c8d399deb909d",
                                                       local_files_only=True, trust_remote_code=False)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(path), revision="4fbe71308d6800b0dc717b8c148c8d399deb909d",
            local_files_only=True, trust_remote_code=False, use_safetensors=True,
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
        self._rewrite_threshold = None
        if rewrite_rows is not None:
            balanced = rewrite_rows
            if (len(balanced) < 4 or any(row["route"] != "balanced" for row in balanced)
                    or sum(row["relevant"] is True for row in balanced) < 2
                    or sum(row["relevant"] is False for row in balanced) < 2):
                raise ValueError("Invalid rewrite development set")
            encoded, _ = self._encode_pairs([(rewrite_balanced(row["query"]), row["sentence"])
                                            for row in balanced])
            scores = self._score(encoded, time.monotonic_ns() + 180_000_000_000)
            negatives = [score for row, score in zip(balanced, scores) if row["relevant"] is False]
            positives = [score for row, score in zip(balanced, scores) if row["relevant"] is True]
            self._rewrite_threshold = max(negatives) + 0.25
            self.calibration["balanced_rewrite"] = {
                "threshold": self._rewrite_threshold, "negative_scores": negatives, "positive_scores": positives,
                "dev_recall": sum(s >= self._rewrite_threshold for s in positives) / len(positives)}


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
        # The first score row is always the original query. Reserve the
        # second view before dispatch, not as an unaccounted retry.
        views = parts + (rewrite_balanced(payload.question),) if route == "balanced" and self._rewrite_threshold is not None else parts
        encoded, total = self._encode_pairs([(part, text) for part in views for _, text in choices.values()])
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
            selected = select_sentences(route, parts, choices, sources, rows[:len(parts)], self._thresholds[route])
            fallback = False
            if not selected and route == "balanced" and self._rewrite_threshold is not None:
                selected = select_balanced_fallback(payload.question, choices, rows[0], rows[1],
                                                    self._rewrite_threshold)
                fallback = bool(selected)
            self.last_diagnostics.update(completed=True, scores=rows, selected=list(selected),
                                         rewrite_threshold=self._rewrite_threshold if route == "balanced" else None,
                                         rewrite_selected=fallback)
            if not selected:
                return GenerationOutput("", (), total, len(encoded), abstained=True)
            evidence = [choices[key] for key in selected]
            citations = tuple(dict.fromkeys(cid for cid, _ in evidence))
            answer = "\n".join(f"{text} [{cid}]" for cid, text in evidence)
            return GenerationOutput(answer, citations, total, len(encoded))
        finally:
            self._lock.release()
