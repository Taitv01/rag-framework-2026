"""Exact prefix reuse parity across edits, deletes, reorder and rollback snapshots."""
from collections import Counter
import random

import numpy as np
from src.core.compact_bm25 import CompactBM25, PrefixCompactBM25


def test_prefix_generations():
    rng = random.Random(42)
    rows = [dict(Counter(rng.choices(["a", "b", "c", "common"], k=i % 7))) for i in range(100)]
    old = PrefixCompactBM25.from_frequencies(rows)
    for edited in (rows + [{"new": 2}], rows[:-1], rows[:70] + [{"x": 3}] + rows[71:],
                   rows[::-1], [], rows + [rows[0]]):
        candidate = PrefixCompactBM25.from_frequencies(edited, previous=old)
        reference = CompactBM25.from_frequencies(edited)
        for query in (["a"], ["common", "a", "a"], ["x", "new"], ["missing"]):
            np.testing.assert_array_equal(candidate.get_scores(query), reference.get_scores(query))
            np.testing.assert_array_equal(np.argsort(candidate.get_scores(query)), np.argsort(reference.get_scores(query)))
        np.testing.assert_array_equal(old.get_scores(["a"]), CompactBM25.from_frequencies(rows).get_scores(["a"]))
    assert PrefixCompactBM25.from_frequencies(rows + [{"new": 1}], previous=old).reused_prefix == len(rows)
