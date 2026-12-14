"""Validate original observations before casting or splitting them."""

import numpy as np
import pytest
from sklearn.model_selection import KFold

from optimal_cutoffs import cv, optimize_decisions, optimize_thresholds


@pytest.mark.parametrize("task", ["binary", "multiclass"])
def test_fractional_labels(task):
    with pytest.raises(ValueError, match="Labels must"):
        optimize_thresholds(
            [0.9, 1.2], [0.1, 0.9] if task == "binary" else np.eye(2), task=task
        )


@pytest.mark.parametrize("average", ["micro", "macro"])
@pytest.mark.parametrize("value", [0.9, 2, 256])
def test_invalid_indicator(average, value):
    with pytest.raises(ValueError, match="binary"):
        optimize_thresholds(
            [[0, 1], [1, value]],
            [[0.1, 0.9], [0.9, 0.8]],
            task="multilabel",
            average=average,
        )


@pytest.mark.parametrize("value", [np.nan, -0.2, 1.2])
def test_invalid_micro_scores(value):
    with pytest.raises(ValueError, match="Probabilities"):
        optimize_thresholds(
            [[0, 1], [1, 0]],
            [[0.1, 0.9], [0.9, value]],
            task="multilabel",
            average="micro",
        )


@pytest.mark.parametrize("scores", [[[0.1, 0.2, 0.7]], [np.nan]])
def test_binary_prediction_shape_and_finiteness(scores):
    fit = optimize_thresholds([0, 1], [0.1, 0.9])
    with pytest.raises(ValueError, match=r"1D|NaN"):
        fit.predict(scores)


@pytest.mark.parametrize("fn", [cv.cross_validate, cv.nested_cross_validate])
def test_validate_before_scoring(fn):
    with pytest.raises(ValueError, match="binary"):
        fn([0, 1, 2] * 10, [0.1, 0.9, 0.9] * 10, mode="expected")


def test_one_task_across_folds():
    y = [[1, 0], [0, 1], [1, 1], [1, 1]]
    p = [[0.9, 0.1], [0.1, 0.9], [0.9, 0.9], [0.9, 0.9]]
    _, scores = cv.cross_validate(y, p, cv=KFold(2), mode="expected")
    np.testing.assert_allclose(scores, [2 / 3, 1])


@pytest.mark.parametrize("p", [[[-1, 2]], [[0.8, 0.8]], [[np.nan, 0.5]]])
def test_decisions_require_probability_rows(p):
    costs = [[0, 1], [1, 0]]
    with pytest.raises(ValueError, match="finite probabilities"):
        optimize_decisions(p, costs)
    fit = optimize_decisions([[0.8, 0.2]], costs)
    with pytest.raises(ValueError, match="finite probabilities"):
        fit.predict(p)


def test_invalid_cost_cannot_win():
    with pytest.raises(ValueError, match="finite"):
        optimize_decisions([[0.8, 0.2]], [[0, np.nan], [1, 0]])
