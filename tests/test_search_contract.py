"""The fitted cutoff must realize the requested objective."""

import numpy as np
import pytest
from scipy import optimize

from optimal_cutoffs import metrics, optimize_thresholds
from optimal_cutoffs.metrics_core import METRICS, get_metric_function


@pytest.fixture
def loss():
    name = "test_mistakes"
    metrics.register(
        name, lambda tp, tn, fp, fn: fp + fn, maximize=False, is_piecewise=True
    )
    yield name
    del METRICS[name]
    get_metric_function.cache_clear()


@pytest.mark.parametrize("method", ["auto", "sort_scan", "minimize", "gradient"])
def test_loss_direction(method, loss):
    y = np.array([0, 1, 1])
    p = np.array([0.1, 0.5, 0.9])
    fit = optimize_thresholds(y, p, metric=loss, method=method)
    np.testing.assert_array_equal(fit.predict(p), y)
    assert fit.score == 0
    if fit.method == "sort_scan":
        assert fit.diagnostics["direction"] == "minimize"


@pytest.mark.parametrize("comparison", [">", ">="])
@pytest.mark.parametrize("y", [[1, 0], [0, 1]])
@pytest.mark.parametrize("use_loss", [True, False])
def test_fallback_respects_ties(monkeypatch, comparison, y, use_loss, loss):
    def fail(*args, **kwargs):
        raise RuntimeError("forced failure")

    monkeypatch.setattr(optimize, "minimize_scalar", fail)
    p = [0.4, 0.4]
    fit = optimize_thresholds(
        y,
        p,
        metric=loss if use_loss else "f1",
        method="minimize",
        comparison=comparison,
        sample_weight=[2 if v else 1 for v in y],
    )
    np.testing.assert_array_equal(fit.predict(p), [1, 1])
    assert fit.score == pytest.approx(1 if use_loss else 0.8)
    assert fit.method == "sort_scan"
    assert "SciPy optimization failed" in fit.summary()


@pytest.mark.parametrize("comparison", [">", ">="])
def test_zero_weight_cannot_move_cutoff(comparison):
    fit = optimize_thresholds(
        [0, 1, 0], [0.1, 0.9, 0.85], sample_weight=[1, 1, 0], comparison=comparison
    )
    assert fit.threshold == pytest.approx(0.5)
    np.testing.assert_array_equal(fit.predict([0.6]), [1])
    assert fit.diagnostics["k_realized"] == 2


def test_direct_scan_counts_predictions_even_on_zero_weight_rows():
    from optimal_cutoffs.algorithms import exact_f1

    p = [0.1, 0.9, 0.85]
    fit = exact_f1([0, 1, 0], p, sample_weight=[1, 1, 0])
    assert fit.diagnostics["k_realized"] == fit.predict(p).sum() == 2
