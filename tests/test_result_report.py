"""Verify the decision against predictions, including unattainable tie splits."""

import json
from itertools import permutations

import numpy as np
import pytest

from optimal_cutoffs import optimize_thresholds


@pytest.mark.parametrize("comparison", [">", ">="])
def test_realized_score_is_invariant_to_input_order(comparison):
    y = np.array([1, 0, 0])
    scores = np.array([0.5, 0.5, 0.1])
    for order in permutations(range(3)):
        idx = list(order)
        result = optimize_thresholds(y[idx], scores[idx], comparison=comparison)
        report = json.loads(json.dumps(result.to_dict()))
        predictions = result.predict(scores)
        tp = np.sum(y * predictions)
        realized = 2 * tp / (y.sum() + predictions.sum())
        assert report["score"] == realized == 2 / 3
        assert report["diagnostics"]["k_realized"] == predictions.sum()
        assert f"Positive if score {comparison} " in result.summary()
        if report["diagnostics"]["tie_discrepancy"]:
            assert "achieved 0.666667" in result.summary()


def test_report_keeps_warnings_without_exporting_the_predictor():
    result = optimize_thresholds([0, 1], [0.1, 0.9])
    result.warnings.append("Check calibration")
    report = result.to_dict()
    result.warnings.clear()
    assert report["warnings"] == ["Check calibration"]
    assert "predict" not in report
    assert report["method"] == "sort_scan"
