"""Joint scoring is calibrated on development data and abstains on ties."""
import math

import pytest

from src.core.joint_evidence_selection import JointCalibration, calibrate_joint, joint_candidate, select_joint


def test_joint_calibration_negative_ceiling():
    rows = [{"relevant": i < 4} for i in range(12)]
    scores = [8.0] * 4 + [0.0] * 8
    policy, report = calibrate_joint(rows, scores, scores)
    assert report["dev_pair_recall"] == 1
    assert max(report["negative_scores"]) < policy.threshold
    assert select_joint({"a": 8, "b": 0}, {"a": 8, "b": 0}, policy) == ("a",)


def test_joint_threshold_and_ambiguity():
    policy = JointCalibration(0, 1, 0, 1, 1)
    assert select_joint({"a": 2, "b": 0}, {"a": 0, "b": 0}, policy) == ("a",)
    assert select_joint({"a": 2, "b": 2}, {"a": 1, "b": 1}, policy) == ()
    assert select_joint({"a": 0}, {"a": 0}, policy) == ()
    assert select_joint({}, {}, policy) == ()


def test_joint_preserves_baseline_and_fails_closed_on_bad_scores():
    policy = JointCalibration(0, 1, 0, 1, 1)
    assert joint_candidate({"a": 4}, {"a": 4}, policy, ("b",)) == ("b",)
    with pytest.raises(ValueError):
        select_joint({"a": 4}, {"b": 4}, policy)
    with pytest.raises(ValueError):
        select_joint({"a": math.nan}, {"a": 4}, policy)
    with pytest.raises(ValueError):
        calibrate_joint([{"relevant": True}] * 12, [0] * 12, [0] * 12)
