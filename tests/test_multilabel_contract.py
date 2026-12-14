"""Check empirical multilabel search against observed binary decisions."""

import numpy as np
import pytest

from optimal_cutoffs import optimize_thresholds

Y = np.array([[0, 0], [1, 0]])
P = np.array([[0.9, 0.1], [0.5, 0.1]])


@pytest.mark.parametrize("comparison", [">", ">="])
@pytest.mark.parametrize("weights", [[1, 1], [1, 3]])
def test_micro_accuracy_includes_negative_decisions(comparison, weights):
    fit = optimize_thresholds(
        Y,
        P,
        task="multilabel",
        average="micro",
        metric="accuracy",
        comparison=comparison,
        sample_weight=weights,
    )
    observed = np.average((fit.predict(P) == Y).mean(axis=1), weights=weights)
    assert observed == pytest.approx(1 - 1 / (2 * sum(weights)))
    assert fit.score == pytest.approx(observed)
    assert fit.method == "coordinate_ascent"


@pytest.mark.parametrize("average", ["micro", "macro"])
def test_unknown_multilabel_method_is_rejected(average):
    with pytest.raises(ValueError, match="method"):
        optimize_thresholds(Y, P, task="multilabel", average=average, method="typo")


def test_explicit_macro_method_reaches_each_binary_fit(monkeypatch):
    from optimal_cutoffs import binary

    original = binary.optimize_metric_binary
    requests = []

    def record(*args, **kwargs):
        requests.append(kwargs["method"])
        return original(*args, **kwargs)

    monkeypatch.setattr(binary, "optimize_metric_binary", record)
    optimize_thresholds(Y, P, task="multilabel", average="macro", method="minimize")
    assert requests == ["minimize", "minimize"]


def test_micro_accuracy_agrees_after_replication_and_row_reversal():
    kwargs = {"task": "multilabel", "average": "micro", "metric": "accuracy"}
    weights = np.array([1, 3])
    weighted = optimize_thresholds(Y, P, sample_weight=weights, **kwargs)
    repeated = optimize_thresholds(
        np.repeat(Y, weights, axis=0)[::-1],
        np.repeat(P, weights, axis=0)[::-1],
        **kwargs,
    )
    np.testing.assert_array_equal(weighted.predict(P), repeated.predict(P))
    assert weighted.score == pytest.approx(repeated.score)


@pytest.mark.parametrize(
    ("comparison", "label", "probability"), [(">", 1, 0.0), (">=", 0, 1.0)]
)
def test_micro_can_include_or_exclude_entire_tied_columns(
    comparison, label, probability
):
    y = np.full((3, 2), label)
    p = np.full((3, 2), probability)
    fit = optimize_thresholds(
        y,
        p,
        task="multilabel",
        average="micro",
        metric="accuracy",
        comparison=comparison,
    )
    np.testing.assert_array_equal(fit.predict(p), y)
    assert fit.score == 1.0


def test_macro_rejects_micro_iteration_limit():
    with pytest.raises(ValueError, match="max_iter"):
        optimize_thresholds(Y, P, task="multilabel", average="macro", max_iter=1)
