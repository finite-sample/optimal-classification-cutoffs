"""Keep fitting and evaluation consistent across the public entry points."""

import copy
import dataclasses
import json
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
from optimal_cutoffs.multiclass import optimize_multiclass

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


@pytest.mark.parametrize(
    ("labels", "scores", "mode"),
    [
        pytest.param([0, 1], [0.1, 0.9], "empirical", id="binary"),
        pytest.param(Y, P, "empirical", id="margin"),
        pytest.param(None, P, "expected", id="joint"),
    ],
)
def test_copy_and_export_preserve_fitted_values(labels, scores, mode):
    fit = optimize_thresholds(labels, scores, mode=mode)
    clone = copy.deepcopy(fit)
    np.testing.assert_array_equal(clone.predict(scores), fit.predict(scores))
    assert clone.to_dict() == fit.to_dict()
    for values in (clone.thresholds, clone.scores):
        with pytest.raises(ValueError, match="read-only"):
            values[...] = 0
    clone.notes.append("Review")
    assert "Review" not in fit.notes
    assert dataclasses.asdict(fit)["diagnostics"] == fit.diagnostics
    assert json.loads(json.dumps(fit.diagnostics)) == fit.diagnostics


@pytest.mark.parametrize("average", ["macro", "weighted"])
def test_comparison_cannot_silently_switch_the_rule(average):
    strict = optimize_thresholds(Y, P, average=average)
    assert (strict.rule, strict.method) == ("largest_margin", "coord_ascent")
    new = np.array([[0.58, 0.23, 0.19]])
    assert np.all(new != strict.thresholds)
    np.testing.assert_array_equal(strict.predict(new), [1])
    with pytest.raises(NotImplementedError, match='method="independent"'):
        optimize_thresholds(Y, P, comparison=">=", average=average)
    for comparison in [">", ">="]:
        explicit = optimize_thresholds(
            Y, P, method="independent", comparison=comparison, average=average
        )
        assert explicit.rule == "highest_eligible"
        assert np.all(new != explicit.thresholds)
        assert not explicit.warnings
        np.testing.assert_array_equal(explicit.predict(new), [0])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"comparison": ">"},
        {"comparison": ">=", "average": "micro"},
        {"comparison": ">=", "metric": "accuracy"},
        {"comparison": ">=", "mode": "expected"},
    ],
)
def test_unaffected_fits_keep_comparison_support(kwargs):
    assert not optimize_thresholds(Y, P, **kwargs).warnings


def test_cv_propagates_an_unsupported_comparison():
    with pytest.raises(NotImplementedError, match='method="independent"'):
        cv.cross_validate(np.tile(Y, 3), np.tile(P, (3, 1)), comparison=">=", cv=3)


def test_independent_comparison_at_each_fitted_boundary():
    # Class 1 sits at its cutoff. If excluded, class 0 wins by fallback.
    for comparison, winner in [(">", 0), (">=", 1)]:
        fit = optimize_thresholds(Y, P, method="independent", comparison=comparison)
        boundary = fit.thresholds[1]
        p = np.array([[0.55, boundary, 0.45 - boundary]])
        np.testing.assert_array_equal(fit.predict(p), [winner])


@pytest.mark.parametrize("average", ["macro", "weighted", "micro"])
def test_multiclass_gradient_never_silently_runs_a_scan(average):
    for fit in (optimize_thresholds, optimize_multiclass):
        with pytest.raises(ValueError, match='method="sort_scan"'):
            fit(Y, P, average=average, method="gradient")


@pytest.mark.parametrize("average", ["macro", "weighted", "micro"])
@pytest.mark.parametrize("method", ["minimize", "sort_scan", "unique_scan"])
def test_multiclass_entry_points_use_the_same_solver(average, method):
    direct = optimize_multiclass(Y, P, average=average, method=method)
    public = optimize_thresholds(Y, P, average=average, method=method)
    np.testing.assert_array_equal(direct.thresholds, public.thresholds)
    np.testing.assert_array_equal(direct.predict(P), public.predict(P))
