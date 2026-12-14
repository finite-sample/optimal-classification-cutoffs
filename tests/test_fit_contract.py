"""Keep fitting and evaluation consistent across the public entry points."""

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from optimal_cutoffs import (
    Average,
    algorithms,
    cv,
    optimize_decisions,
    optimize_thresholds,
)

P = np.array([[0.8, 0.1, 0.1], [0.45, 0.4, 0.15], [0.1, 0.1, 0.8]])
Y = np.arange(3)


@pytest.mark.parametrize(
    ("algorithm", "method", "average", "labels"),
    [
        (algorithms.ovr_margin, "coord_ascent", Average.MACRO, Y),
        (algorithms.ovr_independent, "independent", Average.MACRO, Y),
        (algorithms.macro_independent, "independent", Average.MACRO, np.eye(3)),
        (
            algorithms.micro_coordinate_ascent,
            "coordinate_ascent",
            Average.MICRO,
            np.eye(3),
        ),
    ],
)
def test_direct_algorithms_identify_fit(algorithm, method, average, labels):
    fit = algorithm(labels, P)
    task = "multilabel" if labels.ndim == 2 else "multiclass"
    reference = optimize_thresholds(
        labels, P, task=task, average=average, method=method
    )
    assert fit.method == method
    assert fit.average == average
    assert fit.rule == reference.rule
    assert fit.score == pytest.approx(reference.score)
    np.testing.assert_array_equal(fit.predict(P), reference.predict(P))


@pytest.mark.parametrize(
    ("fit", "p"),
    [
        (optimize_thresholds([0, 1], [0.1, 0.9]), np.array([0.1, 0.9])),
        (optimize_thresholds(Y, P), P),
        (optimize_thresholds(None, P, mode="expected"), P),
        (optimize_thresholds(np.eye(3), P, task="multilabel"), P),
        (optimize_decisions(P, 1 - np.eye(3)), P),
    ],
)
def test_fitted_state_is_protected(fit, p):
    before = fit.predict(p)
    for field in (fit.thresholds, fit.scores):
        with pytest.raises(ValueError, match="read-only"):
            field[:] = 1
        with pytest.raises(ValueError, match=r"cannot set .* flag to True"):
            field.setflags(write=True)
    with pytest.raises(FrozenInstanceError):
        fit.method = "other"
    if fit.diagnostics:
        with pytest.raises(TypeError, match="assignment"):
            fit.diagnostics["changed"] = True
    exported = fit.to_dict()
    exported["scores"].clear()
    assert fit.scores.size > 0
    np.testing.assert_array_equal(fit.predict(p), before)


def test_multiclass_indicator_fits_use_same_labels_as_cv():
    p = np.tile(P, (6, 1))
    y = np.tile(Y, 6)
    one_hot = np.eye(3)[y]
    for labels in (y, one_hot):
        fit = optimize_thresholds(labels, p, task="multiclass")
        np.testing.assert_array_equal(fit.predict(p), y)
        _, scores = cv.cross_validate(labels, p, cv=3, random_state=4)
        np.testing.assert_allclose(scores, 1)


@pytest.mark.parametrize("row", [[0, 0, 0], [1, 1, 0], [0.5, 0.5, 0]])
def test_multiclass_indicators_require_exactly_one_positive(row):
    labels = np.array([row, [0, 1, 0], [0, 0, 1]])
    for fn in (optimize_thresholds, cv.cross_validate):
        with pytest.raises(ValueError, match=r"binary|one true class"):
            fn(labels, P, task="multiclass")


def test_comparison_can_change_the_rule_under_automatic_selection():
    strict = optimize_thresholds(Y, P)
    inclusive = optimize_thresholds(Y, P, comparison=">=")
    assert (strict.rule, strict.method) == ("largest_margin", "coord_ascent")
    assert (inclusive.rule, inclusive.method) == ("highest_eligible", "independent")
    assert "Switched" in inclusive.summary()
    p = np.array([[0.58, 0.23, 0.19]])
    assert np.all(p != strict.thresholds)
    assert np.all(p != inclusive.thresholds)
    np.testing.assert_array_equal(strict.predict(p), [1])
    np.testing.assert_array_equal(inclusive.predict(p), [0])
