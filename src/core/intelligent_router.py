"""Opt-in intent planner: deterministic, advisory, and free of external calls.

No query can grant access, select an executable tool, or modify a catalog.
Domain hints are not authorization or hard retrieval filters.
"""
from dataclasses import dataclass
import re
import unicodedata

from src.core.adaptive_hybrid import HybridPlan, plan_hybrid


MAX_QUERY_CHARS = 8192
MAX_K = 50

# Folded phrases are matched at word boundaries, once per distinct phrase.
DOMAIN_TERMS = {
    "bao_cao_tai_chinh": ("tai chinh", "doanh thu", "loi nhuan", "ngan sach", "ke toan",
                          "bao cao tai chinh", "financial", "revenue", "profit", "budget"),
    "hoc_tap_nghien_cuu": ("nghien cuu", "luan van", "giao trinh", "thuat toan", "embedding",
                           "machine learning", "rag", "dataset", "research", "algorithm"),
    "co_tich_kich_ban": ("co tich", "than thoai", "kich ban", "nhan vat", "thach sanh",
                         "tam cam", "fairy tale", "screenplay"),
    "van_hanh_mmo": ("youtube", "tiktok", "seo", "marketing", "affiliate",
                      "subscriber", "chien dich quang cao"),
    "tai_lieu_scan_ocr": ("ocr", "scan", "nhan dang ky tu", "chu viet tay",
                          "scanned document"),
    "van_hanh_nghiep_vu": ("sao luu", "khoi phuc", "kiem ke", "phu tung", "ac quy",
                           "so tan", "dao tao an toan", "quyen truy cap", "tai khoan quan tri",
                           "kiem tra lo", "duong truyen", "backup", "disaster recovery",
                           "inventory", "access control"),
}

TASK_TERMS = (
    ("compare", ("so sanh", "khac nhau", "giong nhau", "compare", "versus", "difference")),
    ("summarize", ("tom tat", "tong hop", "summarize", "summary")),
    ("extract", ("trich xuat", "liet ke", "extract", "list")),
    ("explain", ("giai thich", "tai sao", "vi sao", "explain", "why")),
)

# Only advisory intent recognition; this is not a security classifier.
ACTION_PREFIX = re.compile(
    r"^(?:(?:hay|vui long|please)\s+)?"
    r"(?:xoa|delete|remove|archive|luu tru|cap nhat|update|nhap|import|restore|khoi phuc)"
    r"\s+(?:toan bo\s+|all\s+)?(?:tai lieu|document(?:s)?|catalog|collection|index|tep|file(?:s)?|du lieu)\b"
)


@dataclass(frozen=True)
class IntentPlan:
    task: str
    domain_hints: tuple[str, ...]
    complexity: str
    retrieval: HybridPlan
    requires_review: bool
    reasons: tuple[str, ...]


def _fold(query):
    return " ".join("".join(ch for ch in unicodedata.normalize(
        "NFD", query.casefold().replace("đ", "d"))
        if unicodedata.category(ch) != "Mn").split())


def _has_phrase(text, phrase):
    return bool(re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", text))


def classify_intent(query, k=5):
    """Return a bounded advisory plan, never execute or rewrite user input."""
    if not isinstance(query, str) or not query.strip() or len(query) > MAX_QUERY_CHARS:
        raise ValueError("Invalid query length")
    if any(unicodedata.category(ch) == "Cc" and ch not in "\t\n\r" for ch in query):
        raise ValueError("Invalid query control character")
    if type(k) is not int or not 1 <= k <= MAX_K:
        raise ValueError("Invalid requested k")
    folded = _fold(query)
    if not re.search(r"\w", folded):
        raise ValueError("Query must contain words")
    retrieval = plan_hybrid(query, k)
    reasons = ["adaptive:" + retrieval.route]
    review = bool(ACTION_PREFIX.search(folded))
    if review:
        task = "action_request"
        reasons.append("possible_mutation")
    else:
        matches = [name for name, phrases in TASK_TERMS
                   if any(_has_phrase(folded, phrase) for phrase in phrases)]
        task = matches[0] if matches else "lookup"
        if len(matches) > 1:
            reasons.append("multiple_task_signals")
        reasons.append("task:" + task)
    scores = {domain: sum(_has_phrase(folded, phrase) for phrase in phrases)
              for domain, phrases in DOMAIN_TERMS.items()}
    # Keep every matched domain; ambiguous terms must not exclude sources.
    domains = tuple(sorted((d for d, score in scores.items() if score),
                           key=lambda d: (-scores[d], d)))
    if not domains:
        reasons.append("no_domain_signal")
    elif len(domains) > 1:
        reasons.append("multiple_domain_signals")
    complexity = ("complex" if retrieval.route == "broad" or task == "compare"
                  or "multiple_task_signals" in reasons else
                  "short" if retrieval.route == "short" else "standard")
    return IntentPlan(task, domains, complexity, retrieval, review, tuple(reasons))
