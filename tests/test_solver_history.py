"""A fitted report must describe the search that produced each cutoff."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import optimize

from optimal_cutoffs import optimize_thresholds
from optimal_cutoffs.optimize import find_optimal_threshold_multiclass

P = np.array([[0.8, 0.1, 0.1], [0.45, 0.4, 0.15], [0.1, 0.1, 0.8]])


@pytest.mark.parametrize(
    ("task", "average", "scope"),
    [
        ("multiclass", "macro", "class"),
        ("multiclass", "weighted", "class"),
        ("multilabel", "macro", "label"),
    ],
)
@pytest.mark.parametrize("failures", [(), (0,), (1, 2), (0, 1, 2)])
def test_solver_history_matches_binary_fits(
    monkeypatch, task, average, scope, failures
):
    y = np.eye(3) if task == "multilabel" else np.arange(3)
    options = {"task": task, "average": average, "sample_weight": [1, 2, 3]}
    scan = optimize_thresholds(y, P, method="sort_scan", **options)
    regular = optimize_thresholds(y, P, method="minimize", **options)
    original = optimize.minimize_scalar
    calls = iter(range(3))

    def selective(*args, **kwargs):
        if next(calls) in failures:
            return SimpleNamespace(success=False)
        return original(*args, **kwargs)

    monkeypatch.setattr(optimize, "minimize_scalar", selective)
    fit = optimize_thresholds(y, P, method="minimize", **options)
    methods = ["sort_scan" if j in failures else "minimize" for j in range(3)]
    report = json.loads(json.dumps(fit.to_dict(), allow_nan=False))
    assert report["method"] == (methods[0] if len(set(methods)) == 1 else "mixed")
    assert report["diagnostics"]["solver_methods"] == methods
    assert len(report["warnings"]) == len(failures)
    expected = regular.thresholds.copy()
    for j, warning in zip(failures, report["warnings"], strict=True):
        expected[j] = scan.thresholds[j]
        assert f"{scope} {j}" in warning
        assert "SciPy" in warning
        assert warning in fit.summary()
    np.testing.assert_array_equal(fit.thresholds, expected)
    assert fit.rule == regular.rule
    if not failures:
        assert fit.warnings == []


def test_micro_reports_one_shared_fallback(monkeypatch):
    monkeypatch.setattr(
        optimize, "minimize_scalar", lambda *a, **kw: SimpleNamespace(success=False)
    )
    for call in (optimize_thresholds, find_optimal_threshold_multiclass):
        fit = call(np.arange(3), P, average="micro", method="minimize")
        assert fit.method == "sort_scan"
        assert fit.diagnostics["solver_methods"] == ("sort_scan",)
        assert len(fit.warnings) == 1
        assert "shared" in fit.warnings[0]
        assert len(set(fit.thresholds)) == 1


@pytest.mark.parametrize(("comparison", "threshold"), [(">", 0.4), (">=", 0.41)])
def test_fallback_keeps_cutoff_tolerance(monkeypatch, comparison, threshold):
    monkeypatch.setattr(
        optimize, "minimize_scalar", lambda *a, **kw: SimpleNamespace(success=False)
    )
    fit = optimize_thresholds(
        [0, 1], [0.4, 0.41], method="minimize", tolerance=0.1, comparison=comparison
    )
    assert fit.threshold == threshold


@pytest.mark.parametrize("average", ["micro", "macro"])
def test_strategy_and_solver_are_distinct(average):
    strategy = "micro" if average == "micro" else "independent"
    fit = optimize_thresholds(np.arange(3), P, average=average, method=strategy)
    count = 1 if average == "micro" else 3
    assert fit.method == strategy
    assert fit.diagnostics["solver_methods"] == ("sort_scan",) * count
    assert "Binary solver: sort_scan" in fit.summary()
    exported = fit.to_dict()
    exported["diagnostics"]["solver_methods"][0] = "changed"
    assert fit.diagnostics["solver_methods"][0] == "sort_scan"


def test_direct_searches_route_through_the_same_solvers(monkeypatch):
    from optimal_cutoffs.optimize import find_optimal_threshold

    monkeypatch.setattr(
        optimize, "minimize_scalar", lambda *a, **kw: SimpleNamespace(success=False)
    )
    direct = find_optimal_threshold_multiclass(
        np.arange(3), P, method="scipy", average="weighted"
    )
    public = optimize_thresholds(
        np.arange(3), P, task="multiclass", method="minimize", average="weighted"
    )
    assert direct.to_dict() == public.to_dict()
    assert direct.method == "sort_scan"
    binary = find_optimal_threshold(
        np.array([0, 1]), np.array([0.4, 0.41]), strategy="scipy", tolerance=0.1
    )
    assert binary.threshold == 0.41
    assert binary.diagnostics["fallback_from"] == "minimize"
    with pytest.raises(ValueError, match="Invalid optimization method"):
        find_optimal_threshold(np.array([0, 1]), np.array([0.4, 0.41]), strategy="typo")


@pytest.mark.parametrize("comparison", [">", ">="])
@pytest.mark.parametrize("average", ["macro", "none", "weighted"])
def test_direct_multiclass_default_preserves_independent_rule(comparison, average):
    direct = find_optimal_threshold_multiclass(
        np.arange(3), P, average=average, comparison=comparison
    )
    assert direct.rule == "highest_eligible"
    assert direct.method == "independent"
    np.testing.assert_allclose(direct.thresholds, [0.625, 0.25, 0.475])


def test_direct_micro_score_measures_single_winner_predictions():
    y = np.arange(3)
    fit = find_optimal_threshold_multiclass(y, P, average="micro")
    assert fit.method == "micro"
    assert fit.scores.shape == (1,)
    assert fit.score == pytest.approx(np.mean(fit.predict(P) == y))


@pytest.mark.parametrize("method", ["gradient", "typo"])
def test_direct_multiclass_rejects_unsupported_methods(method):
    with pytest.raises(ValueError, match="Invalid optimization method"):
        find_optimal_threshold_multiclass(np.arange(3), P, method=method)


def test_unbounded_direct_binary_scores_need_a_scan():
    from optimal_cutoffs.optimize import find_optimal_threshold

    labels = np.array([0, 0, 1])
    scores = np.array([-1.0, 0.0, 1.0])
    fit = find_optimal_threshold(labels, scores, require_probability=False)
    assert fit.method == "sort_scan"
    np.testing.assert_array_equal(fit.predict(scores), labels)
    for strategy in ("scipy", "gradient"):
        with pytest.raises(ValueError, match="sort_scan"):
            find_optimal_threshold(
                labels, scores, strategy=strategy, require_probability=False
            )


@pytest.mark.parametrize("average", ["macro", "weighted", "micro", "none", "auto"])
def test_direct_averaging_forms_report_one_score(average):
    from sklearn.metrics import f1_score

    from optimal_cutoffs import Average

    y = np.arange(3)
    fit = find_optimal_threshold_multiclass(y, P, average=Average(average))
    by_name = find_optimal_threshold_multiclass(y, P, average=average.upper())
    assert fit.to_dict() == by_name.to_dict()
    assert fit.scores.shape == (1,)
    assert fit.score == pytest.approx(
        f1_score(y, fit.predict(P), average=fit.average.value)
    )
