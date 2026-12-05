"""Real local BGE-M3 document cache A/B with edited Vietnamese batches."""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from src.core.embeddings import EmbeddingsManager, DocumentCachedEmbeddings


class Counted:
    def __init__(self, inner):
        self.inner = inner
        self.documents = 0
        self.calls = 0

    def embed_documents(self, texts):
        self.documents += len(texts)
        self.calls += 1
        return self.inner.embed_documents(texts)

    def embed_query(self, text):
        return self.inner.embed_query(text)


def timed(fn, texts):
    start = time.perf_counter()
    vectors = fn(texts)
    return np.asarray(vectors, dtype=np.float64), time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, default=Path("evals/fairy_tales/corpus"))
    parser.add_argument("--model", default="BAAI/bge-m3")
    args = parser.parse_args()
    words = []
    for path in sorted(args.corpus.rglob("*.md")):
        words.extend(path.read_text(encoding="utf-8").split())
    texts = list(dict.fromkeys(" ".join(words[i:i+96]) for i in range(0, len(words), 96)))[:64]
    if len(texts) < 20:
        raise ValueError("Insufficient distinct Vietnamese benchmark chunks")
    inner = EmbeddingsManager(provider="huggingface", model_name=args.model,
                              device="cpu").embeddings.inner
    # Warm exactly the shared underlying model before A/B timings.
    inner.embed_documents(texts[:2])
    a, b = Counted(inner), Counted(inner)
    cache = DocumentCachedEmbeddings(b)
    rows = []
    max_abs = 0.0
    min_cosine = 1.0
    mismatch = False
    batches = [("cold", texts), ("unchanged", texts)]
    count = max(1, len(texts) // 10)
    edited = [text + " Phiên bản cập nhật." if i < count else text
              for i, text in enumerate(texts)]
    batches.append(("edited", edited))
    batches.append(("edited_repeat", edited))
    for i, (name, batch) in enumerate(batches):
        prior = (a.documents, b.documents)
        if i % 2:
            y, tb = timed(cache.embed_documents, batch)
            x, ta = timed(a.embed_documents, batch)
        else:
            x, ta = timed(a.embed_documents, batch)
            y, tb = timed(cache.embed_documents, batch)
        if x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Invalid embedding shape or values")
        diff = float(np.max(np.abs(x-y)))
        norms = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
        if np.any(norms == 0):
            raise ValueError("Zero embedding")
        cosine = float(np.min(np.sum(x*y, axis=1) / norms))
        max_abs = max(max_abs, diff)
        min_cosine = min(min_cosine, cosine)
        # Smaller miss-only batches may change floating-point rounding.
        mismatch |= not np.allclose(x, y, atol=1e-5, rtol=1e-4) or cosine < 0.99999
        rows.append({"phase": name, "documents": len(batch),
                     "legacy_seconds": ta, "cached_seconds": tb,
                     "legacy_documents_embedded": a.documents - prior[0],
                     "cached_documents_embedded": b.documents - prior[1],
                     "max_abs_difference": diff, "min_cosine": cosine})
    stats = cache.document_cache_stats()
    expected = len(texts) + count
    report = {"schema": 1, "scope": "local_document_embedding_component",
              "model": args.model, "device": "cpu", "unique_documents": len(texts),
              "edited_documents": count, "phases": rows,
              "legacy_documents_embedded": a.documents,
              "cached_documents_embedded": b.documents,
              "legacy_model_calls": a.calls, "cached_model_calls": b.calls,
              "cache": stats, "max_abs_difference": max_abs,
              "min_cosine": min_cosine,
              "passed": not mismatch and b.documents == expected}
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
