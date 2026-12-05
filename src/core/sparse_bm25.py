"""Exact BM25Okapi scoring with term postings and corpus-scoped token reuse.

The reference IDF and document-frequency statistics are rebuilt on each
refresh. Only unchanged text tokenization is reused; no stale IDF, deleted
document postings or metadata are carried forward. Preserve the reference
dense score array and legacy sorting semantics, including ties.
"""
import numpy as np
from rank_bm25 import BM25Okapi


class PostingsBM25(BM25Okapi):
    def __init__(self, corpus, **kwargs):
        super().__init__(corpus, **kwargs)
        postings = {}
        for index, frequencies in enumerate(self.doc_freqs):
            for token, frequency in frequencies.items():
                ids, counts = postings.setdefault(token, ([], []))
                ids.append(index)
                counts.append(frequency)
        self._postings = {
            token: (np.asarray(ids, dtype=np.intp), np.asarray(counts, dtype=np.int64))
            for token, (ids, counts) in postings.items()
        }
        self._lengths = np.asarray(self.doc_len)
        self._denominator = self.k1 * (1 - self.b + self.b * self._lengths / self.avgdl)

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


def tokenize_corpus(documents, tokenize, folded, previous=None):
    """Return current corpus tokens; previous is read-only and pruned by rebuilding.

    Exact full text keys avoid partial-hash collisions and metadata-dependent
    reuse. Tokenization is only reused inside the same owning retriever pipeline.
    No cross-process or persistent document text cache.
    """
    previous = previous or {}
    current = {}
    primary, secondary = [], []
    hits = misses = 0
    for doc in documents:
        text = doc.page_content
        tokens = current.get(text)
        if tokens is None:
            tokens = previous.get(text)
        if tokens is None:
            tokens = (tuple(tokenize(text)), tuple(folded(text)))
            misses += 1
        else:
            hits += 1
        current[text] = tokens
        primary.append(tokens[0])
        secondary.append(tokens[1])
    return primary, secondary, current, {"hits": hits, "misses": misses}
