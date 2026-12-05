"""Experimental Vietnamese value-type and contrastive evidence verification.

Only benchmark shadow decisions use this heuristic. Literal type matches and
lexical overlap are necessary checks, not semantic entailment.
"""
from collections import Counter
from dataclasses import dataclass
import math
import re
import unicodedata

NUMBER = r"(?<!\w)\d+(?:[.,]\d+)*(?!\d)"
UNITS = {
    "duration": r"giây|phút|giờ|ngày|tuần|tháng|quý|năm",
    "percent": r"%|phần trăm",
    "temperature": r"độ\s*c|°\s*c|độ\s*f|°\s*f",
    "mass": r"kg|kilôgam|gam|mg|tấn",
    "volume": r"ml|mililít|lít|m³|m3",
    "length": r"mm|cm|km|mét|m",
    "money": r"đồng|vnd|usd|euro",
    "power": r"kw|watt|w|ampe|a",
    "illuminance": r"lux",
}
STOP = frozenset("có được phải cần là bao nhiêu lâu nào khi gì ở một các những và của cho trong trên tại mỗi theo để thì hay không như thế nào sau trước".split())


def normalized(text):
    return unicodedata.normalize("NFC", text).casefold()


def requested_type(query):
    q = normalized(query)
    if re.search(r"\bbao lâu\b|\bthời hạn\b|\bthời gian\b", q):
        return "duration"
    if re.search(r"\bbao nhiêu\s*(?:%|phần trăm)|\btỷ lệ\b", q):
        return "percent"
    # Explicit units following the interrogative or explicit attribute nouns.
    for kind, units in UNITS.items():
        if re.search(r"\bbao nhiêu\s*(?:" + units + r")(?!\w)", q):
            return kind
    attributes = {
        "temperature": r"\bnhiệt độ\b",
        "mass": r"\bkhối lượng\b|\btrọng lượng\b",
        "volume": r"\bdung tích\b|\bthể tích\b",
        "length": r"\bchiều (?:dài|rộng|cao)\b|\bđộ cao\b|\bkhoảng cách\b",
        "money": r"\bchi phí\b|\bmức phí\b|\bgiá tiền\b",
        "power": r"\bcông suất\b|\bdòng điện\b",
        "illuminance": r"\bđộ rọi\b",
    }
    if re.search(r"\bbao nhiêu\b", q):
        kinds = [kind for kind, pattern in attributes.items() if re.search(pattern, q)]
        return kinds[0] if len(kinds) == 1 else None
    return None


def terms(text):
    return {word for word in re.findall(r"[^\W\d_]+", normalized(text))
            if word not in STOP and len(word) > 1}


def span_has_value(kind, sentence, span):
    if kind not in UNITS or not span.strip():
        return False
    text, answer = normalized(sentence), normalized(span)
    if answer not in text:
        return False
    # A numeric mention in the actual reader span must match a typed
    # value in the sentence. Do not infer missing values from other sentences.
    numbers = set(re.findall(NUMBER, answer))
    typed = set(re.findall("(" + NUMBER + r")\s*(?:" + UNITS[kind] + r")(?!\w)", text))
    return bool(numbers & typed)


def sigmoid(x):
    return 1 / (1 + math.exp(-max(-40.0, min(40.0, x))))


def candidate_scores(question, choices, semantic, spans):
    if set(choices) != set(semantic) or set(choices) != set(spans):
        raise ValueError("Typed score coverage mismatch")
    if any(not math.isfinite(semantic[k]) or not math.isfinite(spans[k].margin) for k in choices):
        raise ValueError("Non-finite typed scores")
    kind = requested_type(question)
    if kind is None or not choices:
        return {}
    query_terms = terms(question)
    candidate_terms = {key: terms(text) for key, (_, text) in choices.items()}
    frequencies = Counter(word for words in candidate_terms.values() for word in words)
    weights = {word: 1 + math.log((len(choices) + 1) / (frequencies[word] + 1)) for word in query_terms}
    denominator = sum(weights.values())
    if not denominator:
        return {}
    scores = {}
    for key, (_, text) in choices.items():
        if not span_has_value(kind, text, spans[key].text):
            continue
        overlap = sum(weights[word] for word in query_terms & candidate_terms[key]) / denominator
        if overlap < 0.25:
            continue
        scores[key] = (0.5 * overlap + 0.25 * sigmoid(semantic[key])
                       + 0.25 * sigmoid(spans[key].margin))
    return scores


def top_candidate(scores):
    if any(not math.isfinite(value) or not 0 <= value <= 1 for value in scores.values()):
        raise ValueError("Invalid typed score")
    ranked = sorted(scores, key=lambda key: (-scores[key], key))
    if not ranked or (len(ranked) > 1 and scores[ranked[0]] - scores[ranked[1]] < 0.05):
        return None
    return ranked[0]


@dataclass(frozen=True)
class TypedPolicy:
    threshold: float
    qualified: bool


def select_typed(scores, threshold):
    if not math.isfinite(threshold):
        raise ValueError("Invalid typed threshold")
    key = top_candidate(scores)
    return (key,) if key is not None and scores[key] >= threshold else ()


def calibrate_groups(groups):
    """Set a negative ceiling on whole questions; leave one domain out.

    Groups contain scored candidates and a dev-only expected key or None.
    Hold both positive and unanswerable questions of a domain out together.
    """
    domains = {group["domain"] for group in groups}
    if len(domains) < 6 or len(groups) != 2 * len(domains):
        raise ValueError("Insufficient grouped development")
    for domain in domains:
        rows = [group for group in groups if group["domain"] == domain]
        if len(rows) != 2 or sum(row["expected"] is None for row in rows) != 1:
            raise ValueError("Require a positive and a null question per domain")
    for group in groups:
        if group["expected"] is not None and not isinstance(group["expected"], str):
            raise ValueError("Invalid expected candidate")

    def threshold(rows):
        wrong_scores = []
        for row in rows:
            key = top_candidate(row["scores"])
            if key is not None and key != row["expected"]:
                wrong_scores.append(row["scores"][key])
        return max(0.5, max(wrong_scores, default=0.0) + 0.02)

    correct = wrong = null_correct = 0
    for domain in sorted(domains):
        cutoff = threshold([row for row in groups if row["domain"] != domain])
        for row in (group for group in groups if group["domain"] == domain):
            result = select_typed(row["scores"], cutoff)
            if row["expected"] is None:
                null_correct += not result
            elif result == (row["expected"],):
                correct += 1
            wrong += bool(result and result != (row["expected"],))
    qualified = wrong == 0 and correct * 2 >= len(domains) and null_correct == len(domains)
    policy = TypedPolicy(threshold(groups), qualified)
    return policy, {"threshold": policy.threshold, "qualified": qualified,
                    "domains": len(domains), "cv_positive_correct": correct,
                    "cv_null_correct": null_correct, "cv_wrong_answers": wrong}


def typed_candidate(question, choices, semantic, spans, policy, baseline):
    if baseline:
        return baseline
    if not policy.qualified:
        return ()
    return select_typed(candidate_scores(question, choices, semantic, spans), policy.threshold)
