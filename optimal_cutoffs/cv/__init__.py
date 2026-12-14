"""Cross-validation for threshold optimization.

Clean interface for validating threshold optimization methods.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..api import optimize_thresholds
from ..core import Average, OptimizationResult, Task
from ..metrics_core import (
    METRICS,
    confusion_matrix_from_predictions,
    get_metric_function,
    multiclass_metric_ovr,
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


def _held_out_score(result, truth, probabilities, metric, weights):
    """Evaluate exactly the rule selected on the training rows."""
    # Identical cutoffs can encode different rules for competing classes.
    predicted = result.predict(probabilities)
    if result.task == Task.BINARY:
        counts = confusion_matrix_from_predictions(truth, predicted, weights)
        return get_metric_function(metric)(*counts)
    if result.task == Task.MULTICLASS:
        if truth.ndim == 2:
            truth = truth.argmax(axis=1)
        if predicted.ndim == 1 and metric == "accuracy":
            return float(np.average(predicted == truth, weights=weights))
        classes = np.arange(probabilities.shape[1])
        truth = truth[:, None] == classes
        # Independent empirical fits already return one decision per column.
        if predicted.ndim == 1:
            predicted = predicted[:, None] == classes
    matrices = [
        confusion_matrix_from_predictions(y, decision, weights)
        for y, decision in zip(truth.T, predicted.T, strict=True)
    ]
    average = result.average
    if average == Average.MICRO:
        return get_metric_function(metric)(*np.sum(matrices, axis=0))
    if average in (Average.AUTO, Average.NONE):
        average = Average.MACRO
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
        metric: Metric to optimize and evaluate. Defaults to "f1".
        cv: Number of cross-validation folds. Defaults to 5.
        random_state: Random seed for reproducibility. Optional.
        **optimize_kwargs: Additional arguments passed to optimize_thresholds()

    Returns:
        Arrays of per-fold thresholds and scores.

    Raises:
        ValueError: If `metric` is not a registered metric.

    Examples:
        >>> thresholds, scores = cross_validate(y_true, y_scores, metric="f1", cv=5)
        >>> print(f"CV Score: {np.mean(scores):.3f} ± {np.std(scores):.3f}")
    """
    from sklearn.model_selection import KFold, StratifiedKFold

    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    # Early validation of parameters (in order of priority)

    if metric not in METRICS:
        raise ValueError(
            f"Unknown metric: '{metric}'. Available metrics: {list(METRICS.keys())}"
        )

    # Choose splitter: stratify by default for classification when possible
    if not isinstance(cv, int):
        # cv is already a sklearn splitter object
        splitter = cv
    elif y_true.ndim == 1 and len(np.unique(y_true)) > 1:
        splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)
    else:
        splitter = KFold(n_splits=cv, shuffle=True, random_state=random_state)

    thresholds = []
    scores = []

    for train_idx, test_idx in splitter.split(y_true, y_true):
        y_train, y_test = y_true[train_idx], y_true[test_idx]
        score_train, score_test = y_score[train_idx], y_score[test_idx]
        train_kwargs = dict(optimize_kwargs)
        test_weight = None
        if optimize_kwargs.get("sample_weight") is not None:
            weights = np.asarray(optimize_kwargs["sample_weight"])
            train_kwargs["sample_weight"] = weights[train_idx]
            test_weight = weights[test_idx]

        # Optimize threshold on training set
        result = optimize_thresholds(
            y_train, score_train, metric=metric, **train_kwargs
        )
        threshold = (
            result.threshold if result.task == Task.BINARY else result.thresholds
        )
        score = _held_out_score(result, y_test, score_test, metric, test_weight)
        thresholds.append(threshold)
        scores.append(score)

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
    """Evaluate cutoffs using the outer splits.

    This wrapper validates inner_cv but does not perform inner resampling.

    Args:
        y_true: True labels
        y_score: Predicted scores/probabilities
        metric: Metric to optimize and evaluate. Defaults to "f1".
        inner_cv: Validated for a minimum of two. No inner folds are fitted.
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

    # For now, implement simple nested CV
    # TODO: Full implementation can be added later if needed
    thresholds, scores = cross_validate(
        y_true,
        y_score,
        metric=metric,
        cv=outer_cv,
        random_state=random_state,
        **optimize_kwargs,
    )

    return thresholds, scores
