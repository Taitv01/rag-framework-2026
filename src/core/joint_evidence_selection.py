"""Experimental joint score calibration; not a probability or entailment proof."""
import math
from dataclasses import dataclass
from statistics import median


@dataclass(frozen=True)
class JointCalibration:
    semantic_center: float
    semantic_scale: float
    reader_center: float
    reader_scale: float
    threshold: float

    def score(self, semantic, reader):
        if not math.isfinite(semantic) or not math.isfinite(reader):
            raise ValueError("Non-finite joint input")
        return ((semantic - self.semantic_center) / self.semantic_scale
                + (reader - self.reader_center) / self.reader_scale) / 2


def calibrate_joint(rows, semantic, reader):
    """Freeze equal-weight robust scaling and negative ceiling on dev only."""
    if not (len(rows) == len(semantic) == len(reader) and 8 <= len(rows) <= 26):
        raise ValueError("Invalid joint development coverage")
    if any(not math.isfinite(x) for values in (semantic, reader) for x in values):
        raise ValueError("Non-finite calibration score")
    if any(type(row["relevant"]) is not bool for row in rows):
        raise ValueError("Invalid calibration label")
    positives = [i for i, row in enumerate(rows) if row["relevant"]]
    negatives = [i for i, row in enumerate(rows) if not row["relevant"]]
    if len(positives) < 4 or len(negatives) < 8:
        raise ValueError("Insufficient development hard negatives")
    sc, rc = median(semantic), median(reader)
    ss = max(1.0, median([abs(x - sc) for x in semantic]))
    rs = max(1.0, median([abs(x - rc) for x in reader]))
    preliminary = JointCalibration(sc, ss, rc, rs, 0.0)
    scores = [preliminary.score(s, r) for s, r in zip(semantic, reader)]
    threshold = max(scores[i] for i in negatives) + 0.25
    policy = JointCalibration(sc, ss, rc, rs, threshold)
    return policy, {"semantic_center": sc, "semantic_scale": ss, "reader_center": rc,
                    "reader_scale": rs, "threshold": threshold,
                    "positive_scores": [scores[i] for i in positives],
                    "negative_scores": [scores[i] for i in negatives],
                    "dev_pair_recall": sum(scores[i] >= threshold for i in positives) / len(positives)}


def select_joint(semantic, reader, policy):
    """Require absolute dev-calibrated support and an unambiguous joint top."""
    if set(semantic) != set(reader) or not math.isfinite(policy.threshold):
        raise ValueError("Invalid joint score coverage")
    if not semantic:
        return ()
    scores = {key: policy.score(semantic[key], reader[key]) for key in semantic}
    ranked = sorted(scores, key=lambda key: (-scores[key], key))
    if scores[ranked[0]] < policy.threshold:
        return ()
    if len(ranked) > 1 and scores[ranked[0]] - scores[ranked[1]] < 0.5:
        return ()
    return (ranked[0],)


def joint_candidate(semantic, reader, policy, baseline):
    """Preserve baseline successes; evaluate only an abstention recovery."""
    if baseline:
        return baseline
    return select_joint(semantic, reader, policy)
