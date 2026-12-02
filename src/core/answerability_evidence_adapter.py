"""Experimental answerability reader for natural-language lookup questions.

SQuAD2-style start/end logits versus CLS no-answer score, using only context
offsets. The score is not a probability or proof of factual correctness.
"""
from dataclasses import dataclass
import math
import threading
import time

from src.core.integrated_router import GenerationOutput, NotDispatched
from src.core.local_model_assets import verified_local_assets, verify_weight_digest
from src.core.local_sentence_adapter import sentence_choices
from src.core.semantic_evidence_adapter import (
    SemanticEvidenceAdapter, query_parts, MAX_CANDIDATES, MAX_AGGREGATE_TOKENS,
    MAX_PAIR_TOKENS, MAX_BATCH,
)

QA_MODEL = "deepset/xlm-roberta-base-squad2"
QA_REVISION = "a5fab9908c8d856e8c583fd41ba6d92444e46477"
QA_WEIGHT_SHA256 = "b3b3953828b8bc7794dc785ab29fb35d1efc988531633dd7bcf871728f883dd1"
RERANKER_WEIGHT_SHA256 = "d9e3e081faff1eefb84019509b2f5558fd74c1a05a2c7db22f74174fcedb5286"
DECODER = "semantic_plus_qa_reader_v1"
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
        self.weight_digest = verify_weight_digest(path, QA_WEIGHT_SHA256)
        self.tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True,
                                                       trust_remote_code=False, use_fast=True)
        if not self.tokenizer.is_fast or self.tokenizer.cls_token_id is None:
            raise ValueError("Reader requires fast tokenizer and CLS token")
        self.model = AutoModelForQuestionAnswering.from_pretrained(
            str(path), local_files_only=True, trust_remote_code=False, use_safetensors=True,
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


class AnswerabilityEvidenceAdapter:
    """Use existing semantic selection except for balanced factual lookup.

    One local dispatch, only one of the two model paths runs per request.
    Reader returns the original supporting sentence, not a generated answer.
    Both models must be provisioned by trusted server code.
    """
    def __init__(self, model_dir, reader_dir, profile_id, calibration, development):
        if verified_local_assets(model_dir).name != "4fbe71308d6800b0dc717b8c148c8d399deb909d":
            raise ValueError("Unexpected reranker revision")
        self.reranker_digest = verify_weight_digest(model_dir, RERANKER_WEIGHT_SHA256)
        self.semantic = SemanticEvidenceAdapter(model_dir, profile_id, calibration)
        self.reader = QAReader(reader_dir, development)
        self.profile_id = profile_id
        self.calibration = {"semantic": self.semantic.calibration, "qa": self.reader.calibration}
        self.last_diagnostics = None
        self._lock = threading.Lock()

    def _prepare(self, payload):
        choices = sentence_choices(payload)
        if len(choices) > MAX_CANDIDATES:
            raise ValueError("Too many QA candidates")
        if not choices:
            return choices, [], 1
        items, total = self.reader.prepare([(payload.question, text) for _, text in choices.values()])
        return choices, items, total

    def token_bound(self, payload):
        if query_parts(payload.question)[0] != "balanced":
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
            if query_parts(payload.question)[0] != "balanced":
                self.semantic.last_diagnostics = None
                try:
                    return self.semantic(payload, permit)
                finally:
                    self.last_diagnostics = self.semantic.last_diagnostics
            choices, items, total = self._prepare(payload)
            if total > permit.input_tokens or max(1, len(items)) > permit.max_output_tokens:
                raise ValueError("QA permit exceeded")
            if not items:
                return GenerationOutput("", (), total, 1, abstained=True)
            self.last_diagnostics = {"route": "balanced", "reader": QA_MODEL,
                                     "pairs": len(items), "completed_pairs": 0,
                                     "threshold": self.reader.threshold, "completed": False}
            def progress(n):
                self.last_diagnostics["completed_pairs"] = n
            spans = dict(zip(choices, self.reader.score(items, deadline, progress)))
            selected = select_reader(spans, self.reader.threshold)
            # Diagnostics retain only IDs and numerical margins.
            self.last_diagnostics.update(completed=True, selected=list(selected),
                                         margins={key: value.margin for key, value in spans.items()})
            if not selected:
                return GenerationOutput("", (), total, len(items), abstained=True)
            cid, sentence = choices[selected[0]]
            return GenerationOutput(f"{sentence} [{cid}]", (cid,), total, len(items))
        finally:
            self._lock.release()
