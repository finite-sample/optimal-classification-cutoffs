"""Check returned decisions against explicit payoffs and attainable partitions."""

import json
from itertools import permutations

import numpy as np
import pytest

from optimal_cutoffs import optimize_thresholds

P = np.array([0.1, 0.4, 0.6, 0.9])
W = np.array([1, 1, 1, 10])


def expected_f(p, w, chosen, beta):
    tp = w @ (p * chosen)
    return (1 + beta**2) * tp / (beta**2 * (w @ p) + w @ chosen)


@pytest.mark.parametrize("comparison", [">", ">="])
@pytest.mark.parametrize("beta", [0.5, 1.0, 2.0])
@pytest.mark.parametrize(
    "p", [P, np.array([0.3, 0.3, 0.3, 0.3]), np.array([0, 0.2, 0.2, 1])]
)
def test_expected_scan(p, comparison, beta):
    opts = {"mode": "expected", "beta": beta, "comparison": comparison}
    best = max(expected_f(p, W, p >= t, beta) for t in p)
    replicated = optimize_thresholds(None, np.repeat(p, W), **opts)
    for order in permutations(range(4)):
        idx = list(order)
        result = optimize_thresholds(None, p[idx], sample_weight=W[idx], **opts)
        predicted = result.predict(p)
        assert result.score == pytest.approx(best)
        assert expected_f(p, W, predicted, beta) == pytest.approx(best)
        assert replicated.score == pytest.approx(best)
        assert result.method == "expected_sort_scan"
        assert result.metric == f"expected_f{beta:g}"
        assert f"Positive if score {comparison} " in result.summary()
        assert "calibrated" in result.summary()


@pytest.mark.parametrize("mode", ["bayes", "empirical"])
@pytest.mark.parametrize("comparison", [">", ">="])
def test_utility_routes(mode, comparison):
    opts = {
        "utility": {"tp": 2, "tn": 1, "fp": -1, "fn": -3},
        "mode": mode,
        "comparison": comparison,
    }
    label = np.array([0, 1, 0, 1])
    result = optimize_thresholds(label, P, sample_weight=W, **opts)
    assert result.threshold == pytest.approx(2 / 7)
    assert result.predict(np.array([2 / 7])).item() == (comparison == ">=")
    assert result.score == pytest.approx(np.average([0.6, 0.2, 0.8, 1.7], weights=W))
    assert result.score == pytest.approx(
        optimize_thresholds(np.repeat(label, W), np.repeat(P, W), **opts).score
    )
    assert result.metric == "expected_utility"
    assert result.method == "closed_form"
    assert "sort_scan" not in result.summary()
    assert "f1" not in result.summary()
    assert f"Positive if score {comparison} " in result.summary()
    json.dumps(result.to_dict(), allow_nan=False)


@pytest.mark.parametrize("mode", ["bayes", "expected"])
@pytest.mark.parametrize("w", [[0] * 4, [-1, 1, 1, 1], [1, 2], [np.nan, 1, 1, 1]])
def test_invalid_weights(mode, w):
    kwargs = {"utility": {"fp": -1, "fn": -3}} if mode == "bayes" else {}
    with pytest.raises(ValueError, match=r"[Ww]eights|Length mismatch"):
        optimize_thresholds(None, P, mode=mode, sample_weight=w, **kwargs)


@pytest.mark.parametrize("task", ["multilabel", "multiclass"])
@pytest.mark.parametrize("average", ["macro", "micro"])
def test_matrix_weights(task, average):
    x = np.column_stack([P, 1 - P])
    kwargs = {"mode": "expected", "task": task, "average": average}
    result = optimize_thresholds(None, x, sample_weight=W, **kwargs)
    replicated = optimize_thresholds(None, np.repeat(x, W, axis=0), **kwargs)
    np.testing.assert_allclose(result.scores, replicated.scores)
    if task == "multilabel":
        np.testing.assert_array_equal(result.predict(x), x > result.thresholds)


def test_empirical_f2_penalizes_false_negatives():
    from optimal_cutoffs.binary import optimize_f1_binary

    p = np.array([0.9, 0.8, 0.7, 0.6])
    result = optimize_f1_binary([1, 0, 0, 1], p, beta=2)
    np.testing.assert_array_equal(result.predict(p), [1, 1, 1, 1])
    assert result.score == pytest.approx(10 / 12)


@pytest.mark.parametrize("average", ["macro", "weighted", "micro"])
def test_scoring_after_single_class_assignment(average):
    x = np.array([[0.6, 0.4], [0.6, 0.4]])
    result = optimize_thresholds(
        None, x, mode="expected", task="multiclass", average=average
    )
    np.testing.assert_array_equal(result.predict(x), [0, 0])
    # Class 0 has expected F1 of 0.75, class 1 has zero predicted positives.
    assert result.score == pytest.approx(
        {"macro": 0.375, "weighted": 0.45, "micro": 0.6}[average]
    )


def test_multiclass_bayes_expected_cost_against_all_actions():
    x = np.array([[0.6, 0.3, 0.1], [0.3, 0.4, 0.3], [0.2, 0.1, 0.7]])
    fp = np.array([1, 5, 2])
    fn = np.array([1, 1, 8])
    w = np.array([1, 2, 3])
    loss = fp[None, :] + fn[:, None]
    np.fill_diagonal(loss, 0)
    costs = x @ loss
    result = optimize_thresholds(
        None, x, mode="bayes", fp_costs=fp, fn_costs=fn, sample_weight=w
    )
    np.testing.assert_array_equal(result.predict(x), costs.argmin(axis=1))
    assert result.score == pytest.approx(np.average(costs.min(axis=1), weights=w))
    assert result.metric == "expected_cost"


def test_no_fabricated_scores_without_observations():
    from optimal_cutoffs.bayes_core import (
        bayes_optimal_threshold,
        bayes_thresholds_from_costs,
    )

    for result in [
        bayes_optimal_threshold(1, 3),
        bayes_thresholds_from_costs([1, 2], [2, 1]),
    ]:
        assert result.to_dict()["score"] is None
        assert "unavailable" in result.summary()
        json.dumps(result.to_dict(), allow_nan=False)


def test_report_records_actual_fallback(monkeypatch):
    from scipy import optimize

    def fail(*args, **kwargs):
        raise RuntimeError("forced failure")

    monkeypatch.setattr(optimize, "minimize_scalar", fail)
    result = optimize_thresholds([0, 1, 0, 1], P, method="minimize")
    assert result.method == "sort_scan"
    assert "SciPy optimization failed" in result.summary()


def test_zero_mass_and_weight_units_do_not_move_expected_rule():
    expected = optimize_thresholds(None, P, mode="expected", sample_weight=W)
    for scale in (0.5, 100):
        r = optimize_thresholds(
            None,
            np.append(P, 0.55),
            mode="expected",
            sample_weight=np.append(W * scale, 0),
        )
        assert r.threshold == expected.threshold
        assert r.score == pytest.approx(expected.score)


def test_competing_objectives_rejected():
    with pytest.raises(ValueError, match="utility"):
        optimize_thresholds(None, P, mode="expected", utility={"fp": -1, "fn": -3})


def test_report_distinguishes_rows_and_weights():
    result = optimize_thresholds(None, P, mode="expected", sample_weight=W)
    assert "Predicted positives 2 of 4" in result.summary()
    assert "Positive weight 11 of 13" in result.summary()
    info = result.to_dict()["diagnostics"]
    assert info["positive_weight"] == W @ result.predict(P)
    assert info["total_weight"] == W.sum()


def test_matrix_policy_reports_actual_cost_and_utility():
    from optimal_cutoffs import optimize_decisions
    from optimal_cutoffs.bayes_core import bayes_optimal_decisions

    p = np.array([[0.8, 0.2], [0.4, 0.6]])
    costs = np.array([[0, 1, 0.7], [5, 0, 0.7]])
    # The third action costs 0.7 for either class. The second costs 0.8 or 0.4.
    result = optimize_decisions(p, costs)
    np.testing.assert_array_equal(result.predict(p), [2, 1])
    assert result.score == pytest.approx(0.55)
    assert result.n_classes == 2
    assert result.thresholds.size == 0
    assert result.diagnostics["n_actions"] == 3
    utility = bayes_optimal_decisions(p, utility_matrix=-costs)
    assert utility.score == pytest.approx(-0.55)
    policy = bayes_optimal_decisions(cost_matrix=costs)
    assert policy.to_dict()["score"] is None
    np.testing.assert_array_equal(policy.predict(p), [2, 1])


@pytest.mark.parametrize("average", ["macro", "weighted", "micro"])
def test_cross_validation_scores_the_fitted_multiclass_rule(average):
    from sklearn.metrics import f1_score
    from sklearn.model_selection import PredefinedSplit

    from optimal_cutoffs import cv

    p = np.array(
        [
            [0.8, 0.1, 0.1],
            [0.45, 0.4, 0.15],
            [0.1, 0.1, 0.8],
            [0.55, 0.35, 0.1],
            [0.1, 0.75, 0.15],
            [0.15, 0.2, 0.65],
        ]
    )
    y = np.array([0, 1, 2, 0, 1, 2])
    weights = np.array([1, 1, 1, 3, 1, 1])
    options = {"mode": "expected", "task": "multiclass", "average": average}
    fit = optimize_thresholds(y[:3], p[:3], **options)
    predicted = fit.predict(p[3:])
    if average == "macro":
        np.testing.assert_array_equal(predicted, [0, 1, 2])
    split = PredefinedSplit([-1, -1, -1, 0, 0, 0])
    _, scores = cv.cross_validate(y, p, cv=split, sample_weight=weights, **options)
    assert scores[0] == pytest.approx(
        f1_score(y[3:], predicted, average=average, sample_weight=weights[3:])
    )


def test_expected_helper_accepts_list_labels():
    from optimal_cutoffs.expected import dinkelbach_expected_fbeta_multilabel

    p = np.array([[0.7, 0.3], [0.4, 0.6]])
    fit = dinkelbach_expected_fbeta_multilabel(p, average="weighted", y_true=[0, 1])
    assert np.isfinite(fit.score)


@pytest.mark.parametrize("metric", ["precision", "accuracy", "f1"])
@pytest.mark.parametrize("size", [3, 6])
def test_independent_multiclass_cv_scores_one_winner(metric, size):
    from sklearn.metrics import accuracy_score, f1_score, precision_score
    from sklearn.model_selection import PredefinedSplit

    from optimal_cutoffs import cv

    p = np.tile([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.1, 0.2, 0.7]], (3, 1))
    y = np.tile([0, 1, 2], 3)
    p[-1] = [0.6, 0.3, 0.1]
    options = {"metric": metric, "comparison": ">="}
    if metric == "f1":
        options["method"] = "independent"
    rule = optimize_thresholds(y[:-size], p[:-size], **options)
    assert rule.rule == "highest_eligible"
    pred = rule.predict(p[-size:])
    assert pred.shape == (size,)
    scorer = {"precision": precision_score, "accuracy": accuracy_score, "f1": f1_score}
    extra = (
        {}
        if metric == "accuracy"
        else {"average": "macro", "labels": np.arange(3), "zero_division": 0}
    )
    expected = scorer[metric](y[-size:], pred, **extra)
    split = PredefinedSplit([-1] * (9 - size) + [0] * size)
    _, scores = cv.cross_validate(y, p, cv=split, **options)
    assert scores[0] == pytest.approx(expected)


def test_multilabel_micro_accuracy_scores_all_decisions():
    from sklearn.model_selection import PredefinedSplit

    from optimal_cutoffs import cv

    p = np.array([[0.2, 0.1], [0.8, 0.9], [0.9, 0.3], [0.8, 0.8]])
    y = np.array([[0, 0], [1, 1], [1, 0], [0, 1]])
    opts = {"task": "multilabel", "average": "micro", "metric": "accuracy"}
    fit = optimize_thresholds(y[:2], p[:2], **opts)
    _, scores = cv.cross_validate(y, p, cv=PredefinedSplit([-1, -1, 0, 0]), **opts)
    assert scores[0] == pytest.approx(np.mean(fit.predict(p[2:]) == y[2:]))
