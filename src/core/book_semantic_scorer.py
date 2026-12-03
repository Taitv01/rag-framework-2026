"""Use the existing verified local cross-encoder without changing Router policy."""
from src.core.semantic_evidence_adapter import SemanticEvidenceAdapter


class BookSemanticScorer:
    def __init__(self, model_dir, calibration_rows):
        self.adapter = SemanticEvidenceAdapter(model_dir, "book-semantic", calibration_rows)

    def __call__(self, pairs, remaining_tokens, deadline_ns):
        # Reuse exact asset lock, 512 token pair cap, CPU FP32 and batch limits.
        # Charge encoded pair tokens before dispatch; no threshold or retry.
        if not self.adapter._lock.acquire(blocking=False):
            raise RuntimeError("Book semantic scorer busy")
        try:
            encoded, tokens = self.adapter._encode_pairs(pairs)
            if tokens > remaining_tokens:
                raise ValueError("Book semantic token budget exceeded")
            return self.adapter._score(encoded, deadline_ns), tokens
        finally:
            self.adapter._lock.release()
