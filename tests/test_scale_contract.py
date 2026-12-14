"""Decision rules should be invariant to changes of measurement units."""

import numpy as np
import pytest

from optimal_cutoffs import bayes, optimize_decisions, optimize_thresholds


@pytest.mark.parametrize("cost", [1e-14, 1e308])
def test_equal_cost_units(cost):
    with np.errstate(over="raise", invalid="raise"):
        rule = bayes.BayesOptimal(bayes.UtilitySpec.from_costs(cost, cost))
        np.testing.assert_array_equal(rule.decide(np.array([0.1, 0.9])), [0, 1])
        assert bayes.threshold(cost, cost) == 0.5


@pytest.mark.parametrize("mode", ["empirical", "expected"])
def test_large_weight_units(mode):
    p = [0.1, 0.9]
    with np.errstate(over="raise", invalid="raise"):
        fit = optimize_thresholds([0, 1], p, mode=mode, sample_weight=[1e307, 1e308])
    np.testing.assert_array_equal(fit.predict(p), [0, 1])
    assert fit.score == pytest.approx(1 if mode == "empirical" else 1.8 / 1.91)


@pytest.mark.parametrize("cost", [1e18, 1e308])
def test_exclude_chosen_false_negative_before_summing(cost):
    p = [[0.8, 0.1, 0.1]]
    expected = optimize_decisions(p, [[0, cost + 1, cost + 1], [2, 0, 2], [2, 2, 0]])
    fit = optimize_thresholds(
        None, p, mode="bayes", fp_costs=[1] * 3, fn_costs=[cost, 1, 1]
    )
    np.testing.assert_array_equal(fit.predict(p), [0])
    assert fit.score == pytest.approx(0.4)
    assert fit.score == pytest.approx(expected.score)


def test_large_equal_multiclass_costs():
    p = [[0.1, 0.8, 0.1]]
    with np.errstate(over="raise", invalid="raise"):
        fit = optimize_thresholds(
            None, p, mode="bayes", fp_costs=[1e308] * 3, fn_costs=[1e308] * 3
        )
    np.testing.assert_allclose(fit.thresholds, [0.5] * 3)
    np.testing.assert_array_equal(fit.predict(p), [1])
    assert fit.score == pytest.approx(4e307)
