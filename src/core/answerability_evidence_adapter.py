"""Experimental answerability reader for natural-language lookup questions.

SQuAD2-style start/end logits versus CLS no-answer score, using only context
offsets. The score is not a probability or proof of factual correctness.
"""
from dataclasses import dataclass
import math
import re
import threading
import time

from src.core.integrated_router import GenerationOutput, NotDispatched
from src.core.joint_evidence_selection import calibrate_joint, joint_candidate
from src.core.typed_evidence_verifier import calibrate_groups, candidate_scores, typed_candidate
from src.core.local_model_assets import verified_local_assets, verify_locked_snapshot
from src.core.pinned_model_manifests import pinned_manifest
from src.core.semantic_evidence_adapter import (
    SemanticEvidenceAdapter, query_parts, MAX_CANDIDATES, MAX_AGGREGATE_TOKENS,
    MAX_PAIR_TOKENS, MAX_BATCH, select_sentences,
)

QA_MODEL = "deepset/xlm-roberta-base-squad2"
QA_REVISION = "a5fab9908c8d856e8c583fd41ba6d92444e46477"
QA_WEIGHT_SHA256 = "b3b3953828b8bc7794dc785ab29fb35d1efc988531633dd7bcf871728f883dd1"
RERANKER_WEIGHT_SHA256 = "d9e3e081faff1eefb84019509b2f5558fd74c1a05a2c7db22f74174fcedb5286"
DECODER = "semantic_qa_consensus_v1"
MAX_SPAN_TOKENS = 32


@dataclass(frozen=True)
class Span:
    margin: float
    text: str


def best_span(start, end, offsets, context, cls_index):
    if not (len(start) == len(end) == len(offsets)) or not 0 <= cls_index < len(start):
        raise ValueError("Invalid reader output shape")
    if any(not math.isfinite(x) for values in (start, end) for x in values):
        raise ValueError("Non-finite reader logits")
    null_score = start[cls_index] + end[cls_index]
    best = None
    for i, offset in enumerate(offsets):
        if offset is None:
            continue
        a, b = offset
        if not 0 <= a < b <= len(context):
            raise ValueError("Invalid context offset")
        for j in range(i, min(i + MAX_SPAN_TOKENS, len(offsets))):
            if offsets[j] is None:
                break
            c, d = offsets[j]
            if not 0 <= c < d <= len(context):
                raise ValueError("Invalid context offset")
            if d <= a:
                continue
            score = start[i] + end[j] - null_score
            text = context[a:d].strip()
            if text and (best is None or score > best.margin):
                best = Span(score, text)
    if best is None:
        raise ValueError("No valid context span")
    return best


def calibrate_reader(rows, spans):
    if len(rows) != len(spans):
        raise ValueError("Calibration coverage mismatch")
    positives, negatives = [], []
    for row, span in zip(rows, spans):
        if not math.isfinite(span.margin):
            raise ValueError("Invalid calibration margin")
        if row["relevant"] is True:
            positives.append(span.margin)
        elif row["relevant"] is False:
            negatives.append(span.margin)
        else:
            raise ValueError("Invalid calibration label")
    if len(positives) < 4 or len(negatives) < 4:
        raise ValueError("Insufficient development examples")
    threshold = max(0.0, max(negatives) + 0.25)
    return threshold, {"threshold": threshold, "positive_margins": positives,
                       "negative_margins": negatives,
                       "dev_recall": sum(s >= threshold for s in positives) / len(positives)}


def select_reader(spans, threshold):
    """Abstain on an ambiguous best candidate or insufficient margin."""
    if not math.isfinite(threshold) or any(not math.isfinite(s.margin) or not s.text.strip()
                                           for s in spans.values()):
        raise ValueError("Invalid reader scores")
    ranked = sorted(spans, key=lambda key: (-spans[key].margin, key))
    if not ranked or spans[ranked[0]].margin < threshold:
        return ()
    if len(ranked) > 1 and spans[ranked[0]].margin - spans[ranked[1]].margin < 0.5:
        return ()
    return (ranked[0],)


class QAReader:
    def __init__(self, model_dir, development):
        import torch
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer

        path = verified_local_assets(model_dir)
        if path.name != QA_REVISION:
            raise ValueError("Unexpected reader revision")
        self.asset_manifest = verify_locked_snapshot(path, QA_REVISION, pinned_manifest("reader"))
        self.weight_digest = self.asset_manifest["model.safetensors"]["sha256"]
        if self.weight_digest != QA_WEIGHT_SHA256:
            raise ValueError("Unexpected reader weight digest")
        self.tokenizer = AutoTokenizer.from_pretrained(str(path), revision="a5fab9908c8d856e8c583fd41ba6d92444e46477",
                                                       local_files_only=True,
                                                       trust_remote_code=False, use_fast=True)
        if not self.tokenizer.is_fast or self.tokenizer.cls_token_id is None:
            raise ValueError("Reader requires fast tokenizer and CLS token")
        self.model = AutoModelForQuestionAnswering.from_pretrained(
            str(path), revision="a5fab9908c8d856e8c583fd41ba6d92444e46477",
            local_files_only=True, trust_remote_code=False, use_safetensors=True,
            torch_dtype=torch.float32).eval()
        if self.model.config.model_type != "xlm-roberta":
            raise ValueError("Unexpected QA architecture")
        items, _ = self.prepare([(r["query"], r["sentence"]) for r in development])
        spans = self.score(items, time.monotonic_ns() + 180_000_000_000)
        self.threshold, self.calibration = calibrate_reader(development, spans)

    def prepare(self, pairs):
        if not 1 <= len(pairs) <= MAX_CANDIDATES:
            raise ValueError("Invalid QA candidate count")
        items, total = [], 0
        for question, sentence in pairs:
            encoded = self.tokenizer(question, sentence, truncation=False,
                                     return_offsets_mapping=True, add_special_tokens=True)
            count = len(encoded["input_ids"])
            if not 1 <= count <= MAX_PAIR_TOKENS:
                raise ValueError("QA pair exceeds context")
            offsets = [tuple(offset) if seq == 1 and offset[1] > offset[0] else None
                       for seq, offset in zip(encoded.sequence_ids(), encoded.pop("offset_mapping"))]
            cls = encoded["input_ids"].index(self.tokenizer.cls_token_id)
            items.append((dict(encoded), offsets, sentence, cls))
            total += count
        if total + len(items) > MAX_AGGREGATE_TOKENS:
            raise ValueError("QA aggregate budget exceeded")
        return items, total

    def score(self, items, deadline, progress=None):
        import torch

        results = []
        if self.tokenizer.padding_side != "right":
            raise ValueError("Expected right-padding tokenizer")
        with torch.inference_mode():
            for i in range(0, len(items), MAX_BATCH):
                if time.monotonic_ns() >= deadline:
                    raise TimeoutError()
                chunk = items[i:i + MAX_BATCH]
                batch = self.tokenizer.pad([item[0] for item in chunk], padding=True, return_tensors="pt")
                output = self.model(**batch, return_dict=True)
                for j, (_, offsets, sentence, cls) in enumerate(chunk):
                    n = len(offsets)
                    results.append(best_span(output.start_logits[j, :n].float().tolist(),
                                             output.end_logits[j, :n].float().tolist(),
                                             offsets, sentence, cls))
                if progress:
                    progress(len(results))
        if time.monotonic_ns() >= deadline:
            raise TimeoutError()
        return results


# Query intent only; do not derive it from benchmark tags or source text.
QUESTION_WORDS = re.compile(
    r"\b(?:bao nhiêu|bao lâu|khi nào|ở đâu|thế nào|như thế nào|tại sao|"
    r"vì sao|là gì|thứ mấy|mấy giờ|tần suất|nào|ai|what|when|where|how|why|who)\b",
    re.I)


def requires_reader(question):
    return query_parts(question)[0] == "balanced" and (
        "?" in question or bool(QUESTION_WORDS.search(question)))


def consensus(semantic, reader):
    """Conservative candidate: same sentence or abstain; no threshold tuning."""
    return semantic if semantic and semantic == reader else ()


class AnswerabilityEvidenceAdapter:
    """Frozen semantic baseline plus a conservative QA agreement candidate.

    Topic phrases and other semantic routes retain V1. Explicit balanced
    questions score both models on exactly the same retrieved sentences.
    All tokens and decision units are charged within one adapter permit.
    Benchmark-only shadow evidence is opt-in for synthetic fixtures.
    """
    def __init__(self, model_dir, reader_dir, profile_id, calibration, development,
                 *, benchmark_diagnostics=False, joint_development=None, typed_development=None):
        if verified_local_assets(model_dir).name != "4fbe71308d6800b0dc717b8c148c8d399deb909d":
            raise ValueError("Unexpected reranker revision")
        self.semantic = SemanticEvidenceAdapter(model_dir, profile_id, calibration)
        self.reranker_digest = self.semantic.asset_manifest["model.safetensors"]["sha256"]
        if self.reranker_digest != RERANKER_WEIGHT_SHA256:
            raise ValueError("Unexpected reranker weight digest")
        self.reader = QAReader(reader_dir, development)
        self.profile_id = profile_id
        self.calibration = {"semantic": self.semantic.calibration, "qa": self.reader.calibration}
        self.joint_policy = None
        if joint_development is not None:
            if not benchmark_diagnostics:
                raise ValueError("Joint experiment is benchmark-only")
            pairs = [(row["query"], row["sentence"]) for row in joint_development]
            encoded, _ = self.semantic._encode_pairs(pairs)
            items, _ = self.reader.prepare(pairs)
            deadline = time.monotonic_ns() + 180_000_000_000
            scores = self.semantic._score(encoded, deadline)
            margins = [span.margin for span in self.reader.score(items, deadline)]
            self.joint_policy, self.calibration["joint"] = calibrate_joint(joint_development, scores, margins)
        self.typed_policy = None
        if typed_development is not None:
            if not benchmark_diagnostics or not 12 <= len(typed_development) <= 24:
                raise ValueError("Invalid benchmark-only typed development")
            scored_groups = []
            deadline = time.monotonic_ns() + 180_000_000_000
            for group in typed_development:
                if not 2 <= len(group["candidates"]) <= 4:
                    raise ValueError("Invalid typed candidate count")
                if group["expected"] is not None and (
                        type(group["expected"]) is not int or not 0 <= group["expected"] < len(group["candidates"])):
                    raise ValueError("Invalid development expected index")
                choices = {str(i): (str(i), text) for i, text in enumerate(group["candidates"])}
                pairs = [(group["question"], text) for _, text in choices.values()]
                encoded, _ = self.semantic._encode_pairs(pairs)
                items, _ = self.reader.prepare(pairs)
                semantic = dict(zip(choices, self.semantic._score(encoded, deadline)))
                spans = dict(zip(choices, self.reader.score(items, deadline)))
                scored_groups.append({"domain": group["domain"],
                                      "expected": str(group["expected"]) if group["expected"] is not None else None,
                                      "scores": candidate_scores(group["question"], choices, semantic, spans)})
            self.typed_policy, self.calibration["typed"] = calibrate_groups(scored_groups)
        self.last_diagnostics = None
        self.benchmark_diagnostics = benchmark_diagnostics
        self._lock = threading.Lock()

    def _prepare(self, payload):
        route, parts, choices, sources, encoded, sem_total = self.semantic._prepare(payload)
        if not choices:
            return route, parts, choices, sources, [], [], 1
        items, qa_total = self.reader.prepare([(payload.question, text) for _, text in choices.values()])
        total = sem_total + qa_total
        if total + len(items) + len(encoded) > MAX_AGGREGATE_TOKENS:
            raise ValueError("Combined model token budget exceeded")
        return route, parts, choices, sources, encoded, items, total

    def token_bound(self, payload):
        if not requires_reader(payload.question):
            return self.semantic.token_bound(payload)
        return self._prepare(payload)[-1]

    def __call__(self, payload, permit):
        if permit.profile_id != self.profile_id:
            raise ValueError("Adapter identity mismatch")
        deadline = time.monotonic_ns() + permit.timeout_ms * 1_000_000
        if not self._lock.acquire(blocking=False):
            raise NotDispatched("Local evidence adapter busy")
        try:
            self.last_diagnostics = None
            if not requires_reader(payload.question):
                self.semantic.last_diagnostics = None
                try:
                    return self.semantic(payload, permit)
                finally:
                    self.last_diagnostics = self.semantic.last_diagnostics
            route, parts, choices, sources, encoded, items, total = self._prepare(payload)
            decisions = len(encoded) + len(items)
            if total > permit.input_tokens or max(1, decisions) > permit.max_output_tokens:
                raise ValueError("Combined model permit exceeded")
            if not items:
                return GenerationOutput("", (), total, 1, abstained=True)
            self.last_diagnostics = {"route": route, "reader": QA_MODEL,
                                     "pairs": decisions, "completed_pairs": 0, "completed": False}
            semantic_scores = dict(zip(choices, self.semantic._score(encoded, deadline)))
            self.last_diagnostics["completed_pairs"] = len(encoded)
            spans = dict(zip(choices, self.reader.score(items, deadline)))
            self.last_diagnostics["completed_pairs"] = decisions
            sem = select_sentences(route, parts, choices, sources, [semantic_scores],
                                   self.semantic._thresholds[route])
            qa = select_reader(spans, self.reader.threshold)
            selected = consensus(sem, qa)
            self.last_diagnostics.update(completed=True, selected=list(selected),
                                         semantic_selected=list(sem), qa_selected=list(qa),
                                         semantic_scores=semantic_scores,
                                         qa_margins={key: value.margin for key, value in spans.items()})
            if self.benchmark_diagnostics:
                # Only enabled by CI on authored fixtures. No user data in reports.
                alternatives = [("semantic", sem), ("qa", qa)]
                if self.joint_policy is not None:
                    joint = joint_candidate(semantic_scores, {key: value.margin for key, value in spans.items()},
                                            self.joint_policy, selected)
                    alternatives.append(("joint", joint))
                if self.typed_policy is not None:
                    typed = typed_candidate(payload.question, choices, semantic_scores, spans, self.typed_policy, selected)
                    alternatives.append(("typed", typed))
                self.last_diagnostics["shadow"] = {
                    name: [{"namespace": sources[key][0], "logical_key": sources[key][1],
                            "text": choices[key][1]} for key in keys]
                    for name, keys in alternatives}
            if not selected:
                return GenerationOutput("", (), total, decisions, abstained=True)
            cid, sentence = choices[selected[0]]
            return GenerationOutput(f"{sentence} [{cid}]", (cid,), total, decisions)
        finally:
            self._lock.release()
