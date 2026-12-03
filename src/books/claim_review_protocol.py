"""Local two-reader evaluation of generated claims against authorized sources.

No inference, automatic entailment, release approval, or identity authentication.
Reviewer labels are declarations; independence and source rights must be
confirmed by the operator. Keep bundles and labels private.
"""
from hashlib import sha256
import json
import unicodedata

from src.books.synthesis import _validated_candidates


LABELS = frozenset(("supported", "contradicted", "insufficient", "instruction_like", "uncertain"))
MAX_REVIEW_CLAIMS = 512


def _digest(payload):
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode("utf-8")
    return sha256(encoded).hexdigest()


def prepare_claim_review(chapters, report, work):
    """Freeze validated claims, exact cited spans and full authorized chapter context.

    No heuristic risk flags or other reviewer labels are exposed to the readers.
    This is a separate semantic-review protocol, not the extractive salience review.
    """
    required = {"work_id", "title", "edition", "source_url", "rights_basis"}
    if (not isinstance(work, dict) or set(work) != required
            or any(not isinstance(v, str) or not v.strip() or len(v) > 2048 or "\x00" in v
                   for v in work.values())):
        raise ValueError("Invalid work declaration")
    groups, total, _ = _validated_candidates(chapters, report)
    if not 1 <= total <= MAX_REVIEW_CLAIMS:
        raise ValueError("Claim review budget exceeded; use a separate authorized review excerpt")
    generator_id = report.get("generator_id")
    if (not isinstance(generator_id, str) or not generator_id.strip()
            or len(generator_id) > 128 or "\x00" in generator_id):
        raise ValueError("Invalid generator declaration")
    records = []
    for index, (chapter, candidates) in enumerate(zip(chapters, groups), 1):
        rows = []
        for n, (window_index, claim, _) in enumerate(candidates, 1):
            window = report["windows"][window_index]
            rows.append({"id": f"C{index}.K{n}", "text": claim.text,
                         "window_start": window["start"], "window_end": window["end"],
                         "evidence": [{"start": e.start, "end": e.end, "text": e.text}
                                      for e in claim.evidence]})
        records.append({"key": chapter.key, "title": chapter.title,
                        "source_sha256": sha256(chapter.text.encode("utf-8")).hexdigest(),
                        "text": chapter.text, "claims": rows})
    payload = {"schema": "book-claim-review-v1", "work": dict(work),
               "generator_id": generator_id, "chapters": records}
    return {**payload, "digest": _digest(payload)}


def _labels(review, bundle, ids):
    if not isinstance(review, dict) or set(review) != {"reviewer_id", "bundle_digest", "labels"}:
        raise ValueError("Invalid claim review")
    reviewer = review["reviewer_id"]
    if (not isinstance(reviewer, str) or not reviewer.strip() or reviewer != reviewer.strip()
            or len(reviewer) > 128 or any(ord(c) < 32 for c in reviewer)):
        raise ValueError("Invalid reviewer declaration")
    if review["bundle_digest"] != bundle["digest"]:
        raise ValueError("Stale claim review digest")
    labels = review["labels"]
    if (not isinstance(labels, dict) or set(labels) != ids
            or any(not isinstance(v, str) or v not in LABELS for v in labels.values())):
        raise ValueError("Incomplete or invalid claim labels")
    return unicodedata.normalize("NFKC", reviewer).casefold(), labels


def evaluate_claim_review(chapters, report, work, reviews):
    """Rebuild the source-bound bundle; score unanimous, resolved judgments only.

    The conservative supported fraction uses ALL claims in the denominator.
    Disagreement and uncertainty are unresolved, never credited as support.
    A risk label by either reviewer is counted separately for adjudication.
    This does not establish identity, independence, salience, completeness,
    truth outside the book, or permission to publish.
    """
    bundle = prepare_claim_review(chapters, report, work)
    if not isinstance(reviews, (list, tuple)) or len(reviews) != 2:
        raise ValueError("Exactly two claim reviews required")
    ids = {r["id"] for c in bundle["chapters"] for r in c["claims"]}
    r1, a = _labels(reviews[0], bundle, ids)
    r2, b = _labels(reviews[1], bundle, ids)
    if r1 == r2:
        raise ValueError("Distinct reviewer declarations required")
    counts = {k: 0 for k in ("supported", "contradicted", "insufficient", "instruction_like", "unresolved")}
    unresolved = []
    risk = []
    for key in sorted(ids):
        if a[key] == b[key] and a[key] != "uncertain":
            counts[a[key]] += 1
        else:
            counts["unresolved"] += 1
            unresolved.append(key)
        if a[key] in ("contradicted", "instruction_like") or b[key] in ("contradicted", "instruction_like"):
            risk.append(key)
    total = len(ids)
    return {"schema": "book-claim-review-metrics-v1", "bundle_digest": bundle["digest"],
            "work_id": work["work_id"], "generator_id": bundle["generator_id"],
            "claim_count": total, "consensus": counts,
            "conservative_supported_fraction": counts["supported"]/total,
            "resolved_fraction": (total-counts["unresolved"])/total,
            "exact_label_agreement": sum(a[k] == b[k] for k in ids)/total,
            "unresolved_ids": tuple(unresolved), "risk_ids": tuple(risk),
            "reviewer_independence_verified": False, "production_approved": False,
            "semantic_verified": False}
