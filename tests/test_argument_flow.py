"""Check public entry points against the same explicit problem."""

import numpy as np
import pytest

from optimal_cutoffs import algorithms, optimize_thresholds
from optimal_cutoffs.multiclass import optimize_multiclass
from optimal_cutoffs.multilabel import optimize_multilabel

P = np.array([[0.8, 0.1, 0.1], [0.45, 0.4, 0.15], [0.1, 0.1, 0.8]])
Y = np.eye(3)


@pytest.mark.parametrize(
    ("call", "task", "options"),
    [
        (optimize_multiclass, "multiclass", {"method": "unique_scan"}),
        (optimize_multilabel, "multilabel", {"method": "unique_scan"}),
        (algorithms.ovr_independent, "multiclass", {"method": "independent"}),
        (algorithms.macro_independent, "multilabel", {"method": "independent"}),
    ],
)
def test_explicit_fit_matches_task_entry_point(call, task, options):
    settings = {"sample_weight": [2, 1, 3], "comparison": ">=", "tolerance": 1e-8}
    direct = call(Y, P, **settings, **options)
    public = optimize_thresholds(
        Y, P, task=task, average="macro", **settings, **options
    )
    assert direct.to_dict() == public.to_dict()
    np.testing.assert_array_equal(direct.predict(P), public.predict(P))


@pytest.mark.parametrize(
    "call",
    [
        algorithms.exact_f1,
        algorithms.gradient_ascent,
        algorithms.scipy_optimize,
        algorithms.ovr_independent,
        algorithms.macro_independent,
        algorithms.micro_coordinate_ascent,
        algorithms.ovr_margin,
    ],
)
def test_invalid_comparison_never_becomes_strict_or_inclusive(call):
    binary = call.__module__.endswith(".binary")
    with pytest.raises(ValueError, match="Invalid comparison"):
        call(Y[:, 0] if binary else Y, P[:, 0] if binary else P, comparison="!=")


@pytest.mark.parametrize(
    "options",
    [
        {"mode": "bayes", "utility": {"fp": -1, "fn": -2}, "method": "minimize"},
        {"mode": "bayes", "utility": {"fp": -1, "fn": -2}, "max_iter": 2},
        {"mode": "expected", "tolerance": 0.1},
        {"fn_costs": [1, 2, 3]},
        {"utility": {"fp": -1, "fn": -2}},
    ],
)
def test_reject_ignored_options(options):
    binary = "mode" in options
    with pytest.raises((ValueError, TypeError)):
        optimize_thresholds(
            Y[:, 0] if binary else np.arange(3), P[:, 0] if binary else P, **options
        )


@pytest.mark.parametrize("task", ["multiclass", "multilabel"])
def test_per_column_solver_receives_requested_options(monkeypatch, task):
    from optimal_cutoffs import binary

    calls = []
    original = binary.optimize_metric_binary

    def capture(y, p, **options):
        calls.append(options)
        return original(y, p, **options)

    monkeypatch.setattr(binary, "optimize_metric_binary", capture)
    optimize_thresholds(
        Y,
        P,
        task=task,
        method="minimize",
        average="macro",
        metric="precision",
        sample_weight=[2, 3, 1],
        comparison=">=",
        tolerance=1e-7,
    )
    assert len(calls) == 3
    for options in calls:
        assert options["method"] == "minimize"
        assert options["comparison"] == ">="
        assert options["metric"] == "precision"
        assert options["tolerance"] == 1e-7
        np.testing.assert_array_equal(options["sample_weight"], [2, 3, 1])


def test_cost_cv_uses_metric_only_for_scoring():
    from optimal_cutoffs import cv

    p = np.tile([0.2, 0.7], 5)
    y = np.tile([0, 1], 5)
    _, scores = cv.cross_validate(
        y, p, cv=2, metric="accuracy", mode="bayes", utility={"fp": -1, "fn": -1}
    )
    np.testing.assert_array_equal(scores, [1, 1])


def test_inferred_macro_scoring_is_not_reported_as_explicit():
    fit = optimize_thresholds(np.arange(3), P, average="none", method="independent")
    assert "Using explicit averaging: macro" not in fit.notes
    assert fit.average.value == "macro"
