"""Compare reported scores to decisions and reconstruct nested validation."""

import numpy as np
import pytest
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

from optimal_cutoffs import cv, optimize_decisions, optimize_thresholds

P = np.array([[0.8, 0.1, 0.1], [0.45, 0.4, 0.15], [0.1, 0.1, 0.8]])
Y = np.arange(3)


@pytest.mark.parametrize("mode", ["empirical", "expected"])
@pytest.mark.parametrize("comparison", [">", ">="])
def test_independent_fit_still_selects_one_class(mode, comparison):
    fit = optimize_thresholds(
        Y, P, mode=mode, method="independent", comparison=comparison
    )
    winners = fit.predict(P)
    assert winners.shape == Y.shape
    assert fit.rule == "highest_eligible"
    assert fit.to_dict()["rule"] == fit.rule
    assert fit.rule in fit.summary()
    assert fit.to_dict()["comparison"] == comparison
    if mode == "empirical":
        assert fit.score == pytest.approx(f1_score(Y, winners, average="macro"))
    else:
        np.testing.assert_array_equal(winners, [0, 0, 2])


def test_rule_is_separate_from_search_and_identifies_action_space():
    margin = optimize_thresholds(Y, P, method="coord_ascent")
    joint = optimize_thresholds(None, P, mode="expected", method="coord_ascent")
    assert margin.method == joint.method == "coord_ascent"
    assert margin.rule == "largest_margin"
    assert joint.rule == "highest_eligible"
    labels = optimize_thresholds(np.eye(3), P, task="multilabel")
    assert labels.rule == "per_label"
    assert labels.predict(P).shape == P.shape
    assert optimize_decisions(P, 1 - np.eye(3)).rule == "minimum_expected_cost"


def test_nested_selection_matches_independent_inner_fold_calculation():
    rng = np.random.default_rng(0)
    p = rng.random(90)
    y = rng.binomial(1, p)
    weights = rng.uniform(0.1, 2, len(y))
    cuts, scores = cv.nested_cross_validate(
        y, p, inner_cv=3, outer_cv=5, random_state=4, sample_weight=weights
    )
    outer = StratifiedKFold(5, shuffle=True, random_state=4)
    inner = StratifiedKFold(3, shuffle=True, random_state=4)
    choices = []

    def score(rows, threshold):
        selected = p[rows] > threshold
        w = weights[rows]
        return 2 * (w @ (selected * y[rows])) / (w @ selected + w @ y[rows])

    def tune(rows):
        values = np.sort(p[rows])
        candidates = np.r_[0, (values[1:] + values[:-1]) / 2, 1]
        return max(candidates, key=lambda t: score(rows, t))

    for i, (train, test) in enumerate(outer.split(p, y)):
        differences = [
            score(train[b], tune(train[a])) - score(train[b], 0.5)
            for a, b in inner.split(p[train], y[train])
        ]
        use_fit = np.mean(differences) > 0
        choices.append(use_fit)
        cutoff = tune(train) if use_fit else 0.5
        assert cuts[i] == pytest.approx(cutoff)
        assert scores[i] == pytest.approx(score(test, cutoff))
    assert any(choices)
    assert not all(choices)


@pytest.mark.parametrize("task", ["multiclass", "multilabel"])
def test_nested_ties_select_the_fixed_rule(task):
    y = np.tile(Y, 12)
    p = 0.1 + 0.7 * np.eye(3)[y]
    if task == "multilabel":
        y = np.eye(3)[y]
    cuts, scores = cv.nested_cross_validate(
        y, p, task=task, method="independent", outer_cv=3, inner_cv=2, random_state=3
    )
    np.testing.assert_array_equal(
        cuts, np.full((3, 3), 0 if task == "multiclass" else 0.5)
    )
    np.testing.assert_allclose(scores, 1)


def test_competing_eligible_classes_are_scored_after_assignment():
    y = np.array([0, 1, 2, 0, 1, 2])
    p = np.full((6, 3), 1 / 3)
    fit = optimize_thresholds(y, p, method="independent")
    assert (p > fit.thresholds).all()
    np.testing.assert_array_equal(fit.predict(p), np.zeros(6))
    # Only the first class receives predictions. Its F1 is 4 / (6 + 2).
    assert fit.score == pytest.approx(1 / 6)


@pytest.mark.parametrize(
    "options",
    [
        {"mode": "bayes", "fp_costs": np.ones(3), "fn_costs": np.ones(3)},
        {"average": "none", "method": "independent"},
    ],
)
def test_multiclass_cv_returns_one_scalar_per_fold(options):
    p = np.tile(P, (6, 1))
    y = np.tile(Y, 6)
    _, scores = cv.cross_validate(y, p, cv=3, random_state=5, **options)
    assert scores.shape == (3,)
    expected = []
    for train, test in StratifiedKFold(3, shuffle=True, random_state=5).split(p, y):
        fit = optimize_thresholds(y[train], p[train], **options)
        expected.append(f1_score(y[test], fit.predict(p[test]), average="macro"))
    np.testing.assert_allclose(scores, expected)
