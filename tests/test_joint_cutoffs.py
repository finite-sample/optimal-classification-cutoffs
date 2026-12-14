"""Exhaustive checks independent of the fitted predictor and score code."""

from itertools import product

import numpy as np
import pytest

from optimal_cutoffs import optimize_thresholds

EXAMPLE = np.array([[0.8, 0.1, 0.1], [0.45, 0.4, 0.15], [0.1, 0.1, 0.8]])


def fit(p, **kwargs):
    return optimize_thresholds(None, p, task="multiclass", mode="expected", **kwargs)


def test_one_vs_rest_can_drop_an_entire_class():
    old = fit(EXAMPLE, method="independent")
    result = fit(EXAMPLE)
    assert old.score == pytest.approx(0.508918820531489)
    assert result.score == pytest.approx(0.6537796229026122)
    np.testing.assert_array_equal(result.predict(EXAMPLE), [0, 1, 2])
    assert result.diagnostics["optimality"] == "global"
    assert result.diagnostics["gap_upper_bound"] == 0
    assert result.diagnostics["vectors_evaluated"] == 48
    assert "Global" in result.summary()


def reference(p, w, cuts, inclusive, beta, average):
    labels = []
    for row in p:
        valid = [
            j for j, t in enumerate(cuts) if (row[j] >= t if inclusive else row[j] > t)
        ]
        labels.append(max(valid or range(len(row)), key=row.__getitem__))
    scores = []
    for j in range(p.shape[1]):
        selected = np.array(labels) == j
        tp = sum(w[selected] * p[selected, j])
        fp = sum(w[selected] * (1 - p[selected, j]))
        fn = sum(w[~selected] * p[~selected, j])
        num = (1 + beta**2) * tp
        den = num + fp + beta**2 * fn
        scores.append(num / den if den else 0)
    return np.average(scores, weights=w @ p if average == "weighted" else None)


@pytest.mark.parametrize("comparison", [">", ">="])
@pytest.mark.parametrize("beta", [0.5, 1, 2])
@pytest.mark.parametrize("average", ["macro", "weighted"])
def test_joint_against_all_partitions(comparison, beta, average):
    rng = np.random.default_rng(45)
    for p in [
        EXAMPLE,
        rng.dirichlet(np.ones(3), size=5),
        np.array([[1, 0, 0], [0.5, 0.5, 0], [0.5, 0.25, 0.25], [0.25, 0.25, 0.5]]),
    ]:
        w = np.arange(len(p)) + 1
        kwargs = {
            "comparison": comparison,
            "sample_weight": w,
            "beta": beta,
            "average": average,
        }

        def score(cuts, p=p, w=w):
            return reference(p, w, cuts, comparison == ">=", beta, average)

        grid = [np.unique(np.r_[col, 0, 1]) for col in p.T]
        best = max(map(score, product(*grid)))
        exact = fit(p, method="exact", **kwargs)
        local = fit(p, method="coord_ascent", **kwargs)
        assert exact.score == pytest.approx(best)
        assert score(exact.thresholds) == pytest.approx(best)
        assert score(local.thresholds) == pytest.approx(local.score)
        assert local.score >= fit(p, method="independent", **kwargs).score - 1e-12
        assert local.score <= best + 1e-12
        assert best <= local.diagnostics["upper_bound"] + 1e-12
        for j, choices in enumerate(grid):
            for t in choices:
                trial = local.thresholds.copy()
                trial[j] = t
                assert score(trial) <= local.score + 1e-12


def test_guard_and_large_sample_report():
    p = np.random.default_rng(8).dirichlet(np.ones(4), size=1000)
    with pytest.raises(ValueError, match="exact"):
        fit(p, method="exact")
    result = fit(p)
    assert result.method == "coord_ascent"
    assert result.diagnostics["optimality"] == "approximate"
    assert "upper bound" in result.summary()
    assert result.diagnostics["gap_upper_bound"] >= 0


@pytest.mark.parametrize("method", ["exact", "coord_ascent"])
def test_row_permutation_zero_mass_and_frequency_replication(method):
    p = np.random.default_rng(11).dirichlet(np.ones(3), size=7)
    w = np.array([1, 0, 3, 1, 1, 2, 3])
    result = fit(p, method=method, sample_weight=w)
    for other in [
        fit(p[::-1], method=method, sample_weight=w[::-1]),
        fit(np.repeat(p, w, axis=0), method=method),
        fit(p[w > 0], method=method, sample_weight=5 * w[w > 0]),
    ]:
        assert result.score == pytest.approx(other.score)
        np.testing.assert_array_equal(result.predict(p), other.predict(p))
    assert result.score + result.diagnostics["gap_upper_bound"] == pytest.approx(
        result.diagnostics["upper_bound"]
    )


def test_search_does_not_misrepresent_a_local_solution():
    p = np.random.default_rng(2026).dirichlet(np.ones(3), size=50)
    local = fit(p)
    exact = fit(p, method="exact")
    assert local.method == "coord_ascent"
    assert local.score < exact.score - 1e-6
    assert local.diagnostics["upper_bound"] >= exact.score
    assert exact.diagnostics["upper_bound"] == exact.score


def test_invalid_search_requests_are_not_silently_ignored():
    with pytest.raises(ValueError, match="exact"):
        fit(EXAMPLE, method="typo")
    with pytest.raises(ValueError, match="Joint search"):
        fit(EXAMPLE, method="exact", average="micro")


@pytest.mark.parametrize("method", ["sort_scan", "unique_scan"])
def test_explicit_sorted_scan_selects_independent_search(method):
    result = fit(EXAMPLE, method=method)
    assert result.method == "independent"
    assert result.score == pytest.approx(0.508918820531489)


def test_binary_does_not_silently_ignore_method():
    with pytest.raises(ValueError, match=r"minimize.*auto, sort_scan"):
        optimize_thresholds(None, [0.2, 0.8], mode="expected", method="minimize")


@pytest.mark.parametrize(("requested", "copies"), [("auto", 2), ("exact", 100)])
def test_frequency_replication_cannot_change_the_search_budget(requested, copies):
    # 25 rows cost 1,318,200 entries. Replication alone used to cross both caps.
    p = np.random.default_rng(17).dirichlet(np.ones(3), size=25)
    weighted = fit(p, sample_weight=np.full(len(p), copies), method=requested)
    expanded = fit(np.repeat(p, copies, axis=0), method=requested)
    assert expanded.method == weighted.method == "exact"
    assert expanded.score == pytest.approx(weighted.score)
    np.testing.assert_array_equal(expanded.predict(p), weighted.predict(p))
