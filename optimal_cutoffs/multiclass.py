"""Multi-class classification threshold optimization.

This module implements threshold optimization for multi-class classification
where we have K mutually exclusive classes and must predict exactly one class.

Key approaches:
1. OvR Independent: Treat each class as independent binary, then select one winner
2. Margin Rule: Use argmax(p_j - τ_j) for coupled single-label predictions
3. Micro averaging: Single threshold applied to all classes

The margin rule is Bayes-optimal when costs have OvR structure but requires
coordinate ascent for general metrics like F1.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .core import Average, OptimizationResult, Task
from .validation import validate_multiclass_classification

if TYPE_CHECKING:
    from numpy.typing import ArrayLike


def optimize_ovr_independent(
    y_true: ArrayLike,
    y_score: ArrayLike,
    *,
    metric: str = "f1",
    average: str = "macro",
    method: str = "auto",
    sample_weight: ArrayLike | None = None,
    comparison: str = ">",
    tolerance: float = 1e-10,
) -> OptimizationResult:
    """Optimize multiclass metrics using independent per-class thresholds (OvR).

    Treats each class as an independent binary problem (class vs rest).
    The highest probability among qualifying classes wins. If no class
    qualifies, the highest probability overall wins. The reported score
    evaluates these single winners. Use multilabel for separate decisions.

    Args:
        y_true: True class labels in {0, 1, ..., K-1}. Shape: (n_samples,).
        y_score: Predicted probabilities for each class. Shape: (n_samples, n_classes).
        metric: Metric to optimize per class. Defaults to "f1".
        average: Use "macro" for equal class weights or "weighted" for class support.
        method: Binary optimization method. Defaults to "auto".
        sample_weight: Sample weights. Shape: (n_samples,). Optional.
        comparison: Comparison operator. Defaults to ">".
        tolerance: Numerical tolerance. Defaults to 1e-10.

    Returns:
        Result with per-class thresholds optimized independently

    Raises:
        ValueError: If the averaging strategy is unsupported.

    Examples:
        >>> y_true = [0, 1, 2, 0, 1]
        >>> y_score = [[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8], ...]
        >>> result = optimize_ovr_independent(y_true, y_score, metric="f1")
        >>> predictions = result.predict(y_score)  # One winner per row
    """
    from .binary import optimize_metric_binary

    if average not in {"macro", "weighted"}:
        raise ValueError("Use macro or weighted averaging for this multiclass method")

    # Validate inputs
    y_true, y_score, sample_weight = validate_multiclass_classification(
        y_true, y_score, sample_weight, require_proba=True
    )

    _n_samples, n_classes = y_score.shape

    # Optimize each class vs rest independently
    optimal_thresholds = np.zeros(n_classes, dtype=np.float64)

    for k in range(n_classes):
        # Create binary problem: class k vs rest
        y_true_k = (y_true == k).astype(int)
        y_score_k = y_score[:, k]

        # Optimize threshold for class k
        result_k = optimize_metric_binary(
            y_true_k,
            y_score_k,
            metric=metric,
            method=method,
            sample_weight=sample_weight,
            comparison=comparison,
            tolerance=tolerance,
        )

        optimal_thresholds[k] = result_k.thresholds[0]

    from .metrics_core import compute_multiclass_metrics_from_labels
    from .validation import make_multiclass_predictor

    predict = make_multiclass_predictor(optimal_thresholds, comparison)
    score = compute_multiclass_metrics_from_labels(
        y_true, predict(y_score), metric, average, sample_weight, n_classes
    )
    return OptimizationResult(
        thresholds=optimal_thresholds,
        scores=np.atleast_1d(score),
        predict=predict,
        method="independent" if method == "auto" else method,
        task=Task.MULTICLASS,
        average=Average(average),
        metric=f"{average}_{metric}_ovr_independent",
        n_classes=n_classes,
    )


def optimize_ovr_margin(
    y_true: ArrayLike,
    y_score: ArrayLike,
    *,
    metric: str = "f1",
    average: str = "macro",
    max_iter: int = 30,
    sample_weight: ArrayLike | None = None,
    comparison: str = ">",
    tolerance: float = 1e-10,
) -> OptimizationResult:
    """Optimize multiclass metrics using margin rule with coordinate ascent.

    Uses margin-based prediction: ŷ = argmax_j (p_j - τ_j)
    This ensures exactly one class is predicted per sample (single-label).

    Thresholds are coupled because changing τ_j affects which samples are
    assigned to class j, which affects confusion matrices for all classes.
    Uses coordinate ascent to find local optimum.

    Args:
        y_true: True class labels in {0, 1, ..., K-1}. Shape: (n_samples,).
        y_score: Predicted probabilities for each class. Shape: (n_samples, n_classes).
        metric: Metric to optimize (currently supports "f1" only). Defaults to "f1".
        average: Use "macro" for equal class weights or "weighted" for class support.
        max_iter: Maximum coordinate ascent iterations. Defaults to 30.
        sample_weight: Sample weights. Shape: (n_samples,). Optional.
        comparison: Comparison operator (only ">" supported for margin rule). Defaults
            to ">".
        tolerance: Convergence tolerance. Defaults to 1e-10.

    Returns:
        Result with per-class thresholds optimized via coordinate ascent

    Raises:
        ValueError: If the averaging strategy is unsupported.
        NotImplementedError: If `metric` is not "f1" or `comparison` is not ">".

    Examples:
        >>> result = optimize_ovr_margin(y_true, y_score, metric="f1")
        >>> predictions = result.predict(y_score)  # Exactly one class per sample

    Notes:
        The margin rule is Bayes-optimal when costs have OvR structure:
        C(i,j) = -r_j if i=j, else c_j

        In this case, optimal thresholds are: τ_j = c_j/(c_j + r_j) (closed form!)
    """
    from .optimize import coordinate_ascent_kernel

    if average not in {"macro", "weighted"}:
        raise ValueError("Use macro or weighted averaging for this multiclass method")

    # Validate inputs
    y_true, y_score, sample_weight = validate_multiclass_classification(
        y_true, y_score, sample_weight, require_proba=True
    )

    n_samples, n_classes = y_score.shape

    if metric != "f1":
        raise NotImplementedError("supports 'f1' metric only")

    if comparison != ">":
        raise NotImplementedError(
            "'>' is required for the largest-margin rule. "
            'For inclusive cutoffs, use method="independent" with comparison=">=". '
            "This selects the highest eligible probability instead."
        )

    # Prepare data for coordinate ascent kernel
    from .validation import get_sample_weights

    y_true_int32 = np.asarray(y_true, dtype=np.int32)
    y_score_float64 = np.asarray(y_score, dtype=np.float64, order="C")
    n_samples = len(y_true_int32)
    weights = get_sample_weights(sample_weight, n_samples)

    # Run coordinate ascent
    thresholds, best_score, _history = coordinate_ascent_kernel(
        y_true_int32,
        y_score_float64,
        weights,
        max_iter=max_iter,
        tol=tolerance,
        support_weighted=average == "weighted",
    )

    from .validation import make_margin_predictor

    return OptimizationResult(
        thresholds=thresholds.astype(np.float64),
        scores=np.array([best_score]),
        predict=make_margin_predictor(thresholds),
        method="coord_ascent",
        task=Task.MULTICLASS,
        average=Average(average),
        metric=f"{average}_{metric}_margin_rule",
        n_classes=n_classes,
    )


def optimize_micro_multiclass(
    y_true: ArrayLike,
    y_score: ArrayLike,
    *,
    metric: str = "f1",
    method: str = "auto",
    sample_weight: ArrayLike | None = None,
    comparison: str = ">",
    tolerance: float = 1e-10,
) -> OptimizationResult:
    """Optimize micro-averaged multiclass metrics using single threshold.

    Fit the shared cutoff on pooled one-vs-rest decisions. For single-label
    prediction, the highest probability always wins: if it fails the shared
    cutoff, all other classes fail too and the fallback selects the same class.
    The returned score evaluates these single-label predictions.

    Decision rule: ŷ = argmax{j: p_j ≥ τ} p_j (or argmax p_j if none valid)

    Args:
        y_true: True class labels in {0, 1, ..., K-1}. Shape: (n_samples,).
        y_score: Predicted probabilities for each class. Shape: (n_samples, n_classes).
        metric: Metric to optimize. Defaults to "f1".
        method: Binary optimization method. Defaults to "auto".
        sample_weight: Sample weights. Shape: (n_samples,). Optional.
        comparison: Comparison operator. Defaults to ">".
        tolerance: Numerical tolerance. Defaults to 1e-10.

    Returns:
        Result with single threshold applied to all classes

    Examples:
        >>> result = optimize_micro_multiclass(y_true, y_score, metric="f1")
        >>> result.thresholds  # Same threshold for all classes
        [0.3, 0.3, 0.3]
    """
    from .binary import optimize_metric_binary

    # Validate inputs
    y_true, y_score, sample_weight = validate_multiclass_classification(
        y_true, y_score, sample_weight, require_proba=True
    )

    n_samples, n_classes = y_score.shape

    # Flatten to single binary problem for micro averaging
    # Each (sample, class) pair becomes a binary prediction
    classes = np.arange(n_classes)
    true_binary_flat = (
        np.repeat(y_true, n_classes) == np.tile(classes, n_samples)
    ).astype(int)
    y_score_flat = y_score.ravel()

    # Replicate sample weights if provided
    sample_weight_flat = (
        None if sample_weight is None else np.repeat(sample_weight, n_classes)
    )

    # Optimize single threshold on flattened problem
    result = optimize_metric_binary(
        true_binary_flat,
        y_score_flat,
        metric=metric,
        method=method,
        sample_weight=sample_weight_flat,
        comparison=comparison,
        tolerance=tolerance,
    )

    optimal_threshold = result.thresholds[0]

    from .metrics_core import compute_multiclass_metrics_from_labels
    from .validation import make_multiclass_predictor

    thresholds = np.full(n_classes, optimal_threshold, dtype=np.float64)
    predict = make_multiclass_predictor(thresholds, comparison)
    score = compute_multiclass_metrics_from_labels(
        y_true, predict(y_score), metric, "micro", sample_weight, n_classes
    )

    return OptimizationResult(
        thresholds=thresholds,
        scores=np.atleast_1d(score),
        average=Average.MICRO,
        predict=predict,
        method="micro" if method == "auto" else method,
        task=Task.MULTICLASS,
        metric=f"micro_{metric}",
        n_classes=n_classes,
    )


def optimize_multiclass(
    y_true: ArrayLike,
    y_score: ArrayLike,
    *,
    metric: str = "f1",
    average: str = "macro",
    method: str = "auto",
    sample_weight: ArrayLike | None = None,
    comparison: str = ">",
    tolerance: float = 1e-10,
) -> OptimizationResult:
    """General multiclass threshold optimization with automatic method selection.

    Routes to appropriate algorithm based on averaging strategy and method:

    - Macro + auto/coord_ascent: Margin rule with coordinate ascent (single-label)
    - Macro + independent: Independent OvR optimization (one winner per row)
    - Micro: Single threshold optimization (single-label)

    Args:
        y_true: True class labels in {0, 1, ..., K-1}. Shape: (n_samples,).
        y_score: Predicted probabilities for each class. Shape: (n_samples, n_classes).
        metric: Metric to optimize. Defaults to "f1".
        average: Equal class weights ("macro"), support weights ("weighted"),
            or pooled counts ("micro"). Defaults to "macro".
        method: Optimization method, defaults to "auto":
            - "auto": For macro, uses coord_ascent (margin rule)
            - "coord_ascent": Margin rule with coordinate ascent
            - "independent": Independent per-class optimization (OvR)
            - "sort_scan" or "minimize": Search each class separately, or use
              a single shared cutoff for micro averaging.
        sample_weight: Sample weights. Shape: (n_samples,). Optional.
        comparison: Comparison operator. Defaults to ">".
        tolerance: Numerical tolerance. Defaults to 1e-10.

    Returns:
        Result with optimal thresholds and prediction function

    Raises:
        ValueError: If `average` or `method` is not one of the supported values.
        NotImplementedError: If the largest-margin rule is used with ">=".
            For inclusive cutoffs, use method="independent", comparison=">=".

    Examples:
        >>> # Margin rule (single-label, coordinate ascent)
        >>> result = optimize_multiclass(y_true, y_score, method="coord_ascent")
        >>>
        >>> # Independent optimization (one winner per row)
        >>> result = optimize_multiclass(y_true, y_score, method="independent")
        >>>
        >>> # Micro averaging (single threshold)
        >>> result = optimize_multiclass(y_true, y_score, average="micro")
    """
    from .core import select_method_with_explanation

    if average not in {"macro", "weighted", "micro"}:
        raise ValueError(
            f"Unknown average: {average}. Use 'macro', 'weighted', or 'micro'"
        )
    if method == "auto":
        method, _ = select_method_with_explanation(
            Task.MULTICLASS,
            metric,
            len(np.asarray(y_true)),
            average=Average(average),
        )
    elif method == "unique_scan":
        method = "sort_scan"
    return _fit_multiclass(
        y_true,
        y_score,
        average=Average(average),
        method=method,
        metric=metric,
        comparison=comparison,
        sample_weight=sample_weight,
        tolerance=tolerance,
    )


def _fit_multiclass(
    y_true: ArrayLike,
    y_score: ArrayLike,
    *,
    metric: str,
    average: Average,
    method: str,
    sample_weight: ArrayLike | None = None,
    comparison: str = ">",
    tolerance: float = 1e-10,
    **kwargs,
) -> OptimizationResult:
    """Select the prediction rule before passing a search method to each binary fit."""
    if method == "gradient":
        raise ValueError(
            "Invalid optimization method for multiclass classification: "
            'gradient. Use method="sort_scan" for a cutoff search.'
        )
    if average == Average.MICRO:
        if method not in {"micro", "sort_scan", "minimize"}:
            raise ValueError("Micro averaging requires a shared-cutoff method")
        solver = optimize_micro_multiclass
        kwargs["method"] = "auto" if method == "micro" else method
    else:
        kwargs["average"] = "weighted" if average == Average.WEIGHTED else "macro"
        if method == "coord_ascent":
            solver = optimize_ovr_margin
        elif method in {"independent", "sort_scan", "minimize"}:
            solver = optimize_ovr_independent
            kwargs["method"] = "auto" if method == "independent" else method
        elif method == "micro":
            raise ValueError("The multiclass micro method requires average='micro'")
        else:
            raise ValueError(
                f"Invalid optimization method: '{method}' is not supported for "
                f"multiclass classification"
            )
    return solver(
        y_true,
        y_score,
        metric=metric,
        sample_weight=sample_weight,
        comparison=comparison,
        tolerance=tolerance,
        **kwargs,
    )


__all__ = [
    "optimize_micro_multiclass",
    "optimize_multiclass",
    "optimize_ovr_independent",
    "optimize_ovr_margin",
]
