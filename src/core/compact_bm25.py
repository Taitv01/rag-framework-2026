"""Compact exact Okapi BM25 with reusable per-text frequency statistics.

A refresh is copy-on-write: old readers/rollback state are not mutated.
Global document frequencies, average length and ordered postings are rebuilt
from current rows. Only changed texts are tokenized and counted again.
"""
from array import array
from collections import Counter
import math

import numpy as np


class CompactBM25:
    def __init__(self, corpus, k1=1.5, b=0.75, epsilon=0.25):
        self._build((Counter(tokens) for tokens in corpus), k1, b, epsilon)

    @classmethod
    def from_frequencies(cls, frequencies, k1=1.5, b=0.75, epsilon=0.25):
        instance = cls.__new__(cls)
        instance._build(frequencies, k1, b, epsilon)
        return instance

    def _build(self, frequencies, k1, b, epsilon):
        self.k1, self.b, self.epsilon = k1, b, epsilon
        lengths = []
        postings = {}
        # Native array buffers are 32-bit on supported platforms. Check before
        # using their buffers as NumPy int32 rather than assuming ABI width.
        if array("i").itemsize != 4:
            raise RuntimeError("Compact BM25 requires 32-bit signed int arrays")
        for index, row in enumerate(frequencies):
            length = sum(row.values())
            if index >= 2**31 or length >= 2**31:
                raise ValueError("Compact BM25 int32 capacity exceeded")
            lengths.append(length)
            for token, frequency in row.items():
                if token not in postings:
                    postings[token] = (array("i"), array("i"))
                ids, counts = postings[token]
                ids.append(index)
                counts.append(frequency)
        self._finish(lengths, postings)

    def _finish(self, lengths, postings):
        k1, b, epsilon = self.k1, self.b, self.epsilon
        self.corpus_size = len(lengths)
        self.avgdl = sum(lengths) / self.corpus_size if self.corpus_size else 0.0
        self.idf = {}
        negative = []
        total = 0.0
        # Insertion order mirrors rank_bm25: first occurrence in corpus order.
        for token, (ids, _) in postings.items():
            df = len(ids)
            value = math.log(self.corpus_size - df + 0.5) - math.log(df + 0.5)
            self.idf[token] = value
            total += value
            if value < 0:
                negative.append(token)
        self.average_idf = total / len(self.idf) if self.idf else 0.0
        floor = epsilon * self.average_idf
        for token in negative:
            self.idf[token] = floor
        self._postings = {
            token: (np.frombuffer(ids, dtype=np.int32), np.frombuffer(counts, dtype=np.int32))
            for token, (ids, counts) in postings.items()
        }
        # The numpy views retain the compact buffers, not Python integer lists.
        for ids, counts in self._postings.values():
            ids.setflags(write=False)
            counts.setflags(write=False)
        self._denominator = (
            k1 * (1 - b + b * np.asarray(lengths) / self.avgdl)
            if self.avgdl else np.zeros(self.corpus_size)
        )
        self._denominator.setflags(write=False)

    def get_scores(self, query):
        scores = np.zeros(self.corpus_size)
        for token in query:
            posting = self._postings.get(token)
            if posting is None:
                continue
            ids, counts = posting
            scores[ids] += (self.idf.get(token) or 0) * (
                counts * (self.k1 + 1) / (counts + self._denominator[ids])
            )
        return scores

    @property
    def posting_buffer_bytes(self):
        return sum(ids.nbytes + counts.nbytes for ids, counts in self._postings.values())


def frequency_corpus(documents, tokenize, folded, previous=None):
    """Reuse exact-text frequency maps; never modify a previous generation."""
    previous = previous or {}
    current = {}
    primary, secondary = [], []
    hits = misses = 0
    for doc in documents:
        text = doc.page_content
        pair = current.get(text)
        if pair is None:
            pair = previous.get(text)
        if pair is None:
            pair = (dict(Counter(tokenize(text))), dict(Counter(folded(text))))
            misses += 1
        else:
            hits += 1
        current[text] = pair
        primary.append(pair[0])
        secondary.append(pair[1])
    return primary, secondary, current, {"hits": hits, "misses": misses}

class PrefixCompactBM25(CompactBM25):
    """Copy-on-write exact postings reuse for unchanged frequency-row prefixes.

    Arbitrary edits/reordering remain correct: rebuild the suffix from the first
    changed row. Frequency dictionaries are owned by immutable generation caches.
    """
    @classmethod
    def from_frequencies(cls, frequencies, k1=1.5, b=0.75, epsilon=0.25, previous=None):
        rows = tuple(frequencies)
        instance = cls.__new__(cls)
        instance._rows = rows
        instance.k1, instance.b, instance.epsilon = k1, b, epsilon
        prefix = 0
        if isinstance(previous, cls) and (previous.k1, previous.b, previous.epsilon) == (k1, b, epsilon):
            for old, new in zip(previous._rows, rows):
                if old is not new:
                    break
                prefix += 1
        instance.reused_prefix = prefix
        if not prefix:
            instance._build(rows, k1, b, epsilon)
            instance._lengths = tuple(sum(row.values()) for row in rows)
            return instance
        lengths = list(previous._lengths[:prefix])
        postings = {}
        for token, (ids, counts) in previous._postings.items():
            end = len(ids) if ids[-1] < prefix else int(np.searchsorted(ids, prefix))
            if end:
                postings[token] = (ids[:end], counts[:end])
        tail = {}
        for index in range(prefix, len(rows)):
            row = rows[index]
            length = sum(row.values())
            if index >= 2**31 or length >= 2**31:
                raise ValueError("Compact BM25 int32 capacity exceeded")
            lengths.append(length)
            for token, count in row.items():
                ids, counts = tail.setdefault(token, ([], []))
                ids.append(index)
                counts.append(count)
        for token, (ids, counts) in tail.items():
            suffix = (np.asarray(ids, dtype=np.int32), np.asarray(counts, dtype=np.int32))
            if token in postings:
                old_ids, old_counts = postings[token]
                suffix = (np.concatenate((old_ids, suffix[0])),
                          np.concatenate((old_counts, suffix[1])))
            postings[token] = suffix
        instance._lengths = tuple(lengths)
        instance._finish(lengths, postings)
        return instance
