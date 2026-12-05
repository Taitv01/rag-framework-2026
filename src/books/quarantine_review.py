"""Private human-only review of source quarantine flags, not release approval.

Scan authorized chapter sentences with the existing quarantine pattern. This
is an independent source preflight, not an observed generator omission log.
Never feed the appendix or reviewer declarations into model prompts.
"""
import unicodedata

from src.books.claim_review_protocol import _digest
from src.books.evidence_review import INSTRUCTION, _normalize
from src.books.review_protocol import prepare_review


LABELS = frozenset(("editorial", "instruction_like", "uncertain"))


def prepare_quarantine_review(chapters, work):
    """Bind full context, edition, rule version, title and exact sentence IDs."""
    source = prepare_review(chapters, work)
    flagged = []
    for index, chapter in enumerate(source["chapters"], 1):
        if INSTRUCTION.search(_normalize(chapter["title"])):
            flagged.append({"id": f"C{index}.T", "chapter_key": chapter["key"],
                            "kind": "title", "text": chapter["title"]})
        for sentence in chapter["sentences"]:
            if INSTRUCTION.search(_normalize(sentence["text"])):
                flagged.append({**sentence, "chapter_key": chapter["key"],
                                "kind": "sentence", "source_sha256": chapter["sha256"]})
    payload = {"schema": "book-quarantine-review-v1", "source": source,
               "rule": {"pattern": INSTRUCTION.pattern, "flags": INSTRUCTION.flags},
               "flagged": flagged}
    return {**payload, "digest": _digest(payload)}


def _labels(review, bundle, ids):
    if not isinstance(review, dict) or set(review) != {"reviewer_id", "bundle_digest", "labels"}:
        raise ValueError("Invalid quarantine review")
    reviewer = review["reviewer_id"]
    if (not isinstance(reviewer, str) or not reviewer.strip() or reviewer != reviewer.strip()
            or len(reviewer) > 128 or any(ord(c) < 32 for c in reviewer)):
        raise ValueError("Invalid reviewer declaration")
    if review["bundle_digest"] != bundle["digest"]:
        raise ValueError("Stale quarantine review digest")
    labels = review["labels"]
    if (not isinstance(labels, dict) or set(labels) != ids
            or any(not isinstance(v, str) or v not in LABELS for v in labels.values())):
        raise ValueError("Incomplete or invalid quarantine labels")
    return unicodedata.normalize("NFKC", reviewer).casefold(), labels


def review_quarantined_source(chapters, work, reviews):
    """Produce a separate human-only editorial appendix, never a model allowlist.

    Rebuild the source bundle before scoring; both readers must label every
    flagged item. Only unanimously editorial items appear in the appendix.
    A risk vote or uncertainty is retained as an unresolved review item.
    No change to original quarantine or generated summary acceptance.
    """
    bundle = prepare_quarantine_review(chapters, work)
    if not isinstance(reviews, (list, tuple)) or len(reviews) != 2:
        raise ValueError("Exactly two quarantine reviews required")
    ids = {row["id"] for row in bundle["flagged"]}
    r1, a = _labels(reviews[0], bundle, ids)
    r2, b = _labels(reviews[1], bundle, ids)
    if r1 == r2:
        raise ValueError("Distinct reviewer declarations required")
    appendix, excluded, unresolved = [], [], []
    for row in bundle["flagged"]:
        key = row["id"]
        if a[key] == b[key] == "editorial":
            appendix.append(dict(row))
        elif a[key] == b[key] == "instruction_like":
            excluded.append(key)
        else:
            unresolved.append(key)
    if len(appendix) + len(excluded) + len(unresolved) != len(ids):
        raise RuntimeError("Incomplete quarantine review accounting")
    return {"schema": "book-quarantine-editorial-appendix-v1",
            "scope": "private_human_only_source_review",
            "bundle_digest": bundle["digest"],
            "review_digest": _digest({"bundle_digest": bundle["digest"], "reviews": reviews}),
            "work_id": work["work_id"], "flagged_count": len(ids),
            "editorial_count": len(appendix), "editorial_appendix": appendix,
            "instruction_like_ids": excluded, "unresolved_ids": unresolved,
            "risk_vote_ids": [row["id"] for row in bundle["flagged"]
                              if "instruction_like" in (a[row["id"]], b[row["id"]])],
            "automatically_restored": False, "model_input_allowed": False,
            "reviewer_independence_verified": False, "production_approved": False,
            "semantic_verified": False, "summary_complete": False}
