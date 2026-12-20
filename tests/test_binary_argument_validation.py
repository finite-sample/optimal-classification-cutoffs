"""The binary helper rejects bad arguments on every solver path."""

import numpy as np
import pytest

from optimal_cutoffs.optimize import find_optimal_threshold

LABELS = np.array([0, 0, 1, 0])
SCORES = np.array([0.1, 0.7, 0.8, 0.9])


@pytest.mark.parametrize("strategy", ["sort_scan", "minimize", "gradient", "auto"])
def test_unknown_metric_is_a_value_error(strategy):
    with pytest.raises(ValueError, match="Unknown metric 'oops'"):
        find_optimal_threshold(LABELS, SCORES, metric="oops", strategy=strategy)


@pytest.mark.parametrize("strategy", ["sort_scan", "minimize", "gradient", "auto"])
@pytest.mark.parametrize("operator", ["<", "<=", "=", "gt"])
def test_unsupported_operator_is_rejected_not_read_as_greater_than(strategy, operator):
    with pytest.raises(ValueError, match="comparison operator"):
        find_optimal_threshold(LABELS, SCORES, strategy=strategy, operator=operator)


@pytest.mark.parametrize("operator", [">", ">="])
def test_supported_operators_still_fit(operator):
    fit = find_optimal_threshold(LABELS, SCORES, operator=operator)
    assert fit.to_dict()["comparison"] == operator
