"""Cross-validation for threshold optimization.

Clean interface for validating threshold optimization methods.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..api import optimize_thresholds
from ..core import Average, OptimizationResult, Task, infer_task_with_explanation
from ..metrics_core import (
    METRICS,
    compute_multiclass_metrics_from_labels,
    confusion_matrix_from_predictions,
    get_metric_function,
    multiclass_metric_ovr,
    should_maximize_metric,
)
from ..validation import (
    validate_binary_labels,
    validate_multiclass_labels,
    validate_multilabel_inputs,
)

if TYPE_CHECKING:
    from numpy.typing import ArrayLike
    from sklearn.model_selection import BaseCrossValidator

__all__ = [
    "OptimizationResult",
    "cross_validate",
    "nested_cross_validate",
    "optimize_thresholds",
]


def _held_out_score(fit, truth, predicted, metric, weights):
    """Evaluate predictions against observed labels using the fitted averaging rule."""
    if fit.task == Task.BINARY:
        counts = confusion_matrix_from_predictions(truth, predicted, weights)
        return get_metric_function(metric)(*counts)
    average = fit.average
    if average in (Average.AUTO, Average.NONE):
        average = Average.MACRO
    if fit.task == Task.MULTICLASS:
        return compute_multiclass_metrics_from_labels(
            truth, predicted, metric, average.value, weights, fit.n_classes
        )
    matrices = [
        confusion_matrix_from_predictions(y, decision, weights)
        for y, decision in zip(truth.T, predicted.T, strict=True)
    ]
    if average == Average.MICRO:
        return get_metric_function(metric)(*np.sum(matrices, axis=0))
    return multiclass_metric_ovr(matrices, metric, average.value)


def cross_validate(
    y_true: ArrayLike,
    y_score: ArrayLike,
    *,
    metric: str = "f1",
    cv: int | BaseCrossValidator = 5,
    random_state: int | None = None,
    **optimize_kwargs,
) -> tuple[np.ndarray, np.ndarray]:
    """Cross-validate threshold optimization.

    Args:
        y_true: True labels
        y_score: Predicted scores/probabilities
        metric: Registered metric to optimize and evaluate. Defaults to "f1".
        cv: Number of cross-validation folds. Defaults to 5.
        random_state: Random seed for reproducibility. Optional.
        **optimize_kwargs: Additional arguments passed to optimize_thresholds()

    Returns:
        Arrays of per-fold thresholds and scores.

    Examples:
        >>> thresholds, scores = cross_validate(y_true, y_scores, metric="f1", cv=5)
        >>> print(f"CV Score: {np.mean(scores):.3f} ± {np.std(scores):.3f}")
    """
    return _evaluate(y_true, y_score, metric, cv, random_state, optimize_kwargs)


def _folds(y, p, cv, seed, options):
    from sklearn.model_selection import KFold, StratifiedKFold

    splitter = cv
    if isinstance(cv, int):
        stratified = y.ndim == 1 and len(np.unique(y)) > 1
        splitter = (StratifiedKFold if stratified else KFold)(
            n_splits=cv, shuffle=True, random_state=seed
        )
    for train, test in splitter.split(p, y):
        kwargs = options.copy()
        test_weight = None
        if kwargs.get("sample_weight") is not None:
            weights = np.asarray(kwargs["sample_weight"])
            kwargs["sample_weight"] = weights[train]
            test_weight = weights[test]
        yield y[train], p[train], kwargs, y[test], p[test], test_weight


def _baseline(task, p, comparison):
    from ..validation import (
        make_binary_predictor,
        make_label_predictor,
        make_multiclass_predictor,
    )

    if task == Task.BINARY:
        return 0.5, make_binary_predictor(0.5, comparison)
    if task == Task.MULTICLASS:
        cuts = np.zeros(p.shape[1])
        return cuts, make_multiclass_predictor(cuts, comparison)
    cuts = np.full(p.shape[1], 0.5)
    return cuts, make_label_predictor(cuts, comparison)


def _select_baseline(y, p, metric, cv, seed, options):
    differences = []
    for yt, pt, kwargs, yv, pv, w in _folds(y, p, cv, seed, options):
        fit = optimize_thresholds(yt, pt, metric=metric, **kwargs)
        _, baseline = _baseline(fit.task, pt, options.get("comparison", ">"))
        tuned = _held_out_score(fit, yv, fit.predict(pv), metric, w)
        fixed = _held_out_score(fit, yv, baseline(pv), metric, w)
        differences.append(tuned - fixed)
    direction = 1 if should_maximize_metric(metric) else -1
    return direction * np.mean(differences) <= 0


def _evaluate(y, p, metric, cv, seed, options, inner_cv=None):
    if metric not in METRICS:
        raise ValueError(
            f"Unknown metric: '{metric}'. Available metrics: {list(METRICS)}"
        )
    # A fold can accidentally have row sums of one on a multilabel task.
    y, p = np.asarray(y), np.asarray(p)
    task = options.get("task", Task.AUTO)
    if isinstance(task, str):
        task = Task(task.lower())
    if task == Task.AUTO:
        task, _, _ = infer_task_with_explanation(y, p)
    if task == Task.BINARY:
        y = validate_binary_labels(y)
    elif task == Task.MULTILABEL:
        y, p = validate_multilabel_inputs(y, p)
    else:
        if p.ndim != 2:
            raise ValueError("Multiclass scores must be 2D")
        if y.ndim == 2:
            y, p = validate_multilabel_inputs(y, p)
            if np.any(y.sum(axis=1) != 1):
                raise ValueError("Multiclass indicators require one true class per row")
            y = y.argmax(axis=1)
        y = validate_multiclass_labels(y, p.shape[1])
    options = {**options, "task": task}
    thresholds, scores = [], []
    for yt, pt, kwargs, yv, pv, w in _folds(y, p, cv, seed, options):
        fixed = inner_cv is not None and _select_baseline(
            yt, pt, metric, inner_cv, seed, kwargs
        )
        fit = optimize_thresholds(yt, pt, metric=metric, **kwargs)
        if fixed:
            cutoff, predict = _baseline(fit.task, pt, kwargs.get("comparison", ">"))
        else:
            cutoff = fit.threshold if fit.task == Task.BINARY else fit.thresholds
            predict = fit.predict
        thresholds.append(cutoff)
        scores.append(_held_out_score(fit, yv, predict(pv), metric, w))
    return np.array(thresholds), np.array(scores)


def nested_cross_validate(
    y_true: ArrayLike,
    y_score: ArrayLike,
    *,
    metric: str = "f1",
    inner_cv: int = 3,
    outer_cv: int = 5,
    random_state: int | None = None,
    **optimize_kwargs,
) -> tuple[np.ndarray, np.ndarray]:
    """Compare tuning with a fixed rule inside each outer training split.

    Inner folds compare mean held-out scores against 0.5 for binary and
    multilabel decisions or the highest probability for multiclass. Ties
    favor the fixed rule. The outer test rows never enter selection. Input
    scores must already be out of sample for the underlying classifier.

    Args:
        y_true: True labels
        y_score: Predicted scores/probabilities
        metric: Registered metric to optimize and evaluate. Defaults to "f1".
        inner_cv: Number of folds used to select between tuning and the fixed rule.
        outer_cv: Number of outer CV folds (for evaluation). Defaults to 5.
        random_state: Random seed for reproducibility. Optional.
        **optimize_kwargs: Additional arguments passed to optimize_thresholds()

    Returns:
        Arrays of outer-fold cutoffs and held-out scores.

    Raises:
        ValueError: If either fold count is less than two.
    """
    # Validate CV parameters
    if inner_cv < 2:
        raise ValueError(
            f"k-fold cross-validation requires at least one train/test split, got "
            f"inner_cv={inner_cv}"
        )
    if outer_cv < 2:
        raise ValueError(
            f"k-fold cross-validation requires at least one train/test split, got "
            f"outer_cv={outer_cv}"
        )

    return _evaluate(
        y_true, y_score, metric, outer_cv, random_state, optimize_kwargs, inner_cv
    )
