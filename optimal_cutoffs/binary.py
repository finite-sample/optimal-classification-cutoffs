"""Binary classification threshold optimization.

This module implements threshold optimization for binary classification problems
where we have a single decision threshold τ and predict positive if p ≥ τ.

Key algorithms:
- optimize_f1_binary(): Sort-and-scan O(n log n) for F-measures
- optimize_utility_binary(): Closed-form O(1) for linear utilities
- optimize_metric_binary(): General metric optimization

All functions assume calibrated probabilities: E[y|p] = p
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from .core import Task, binary_decision, select_method_with_explanation
from .validation import (
    _validate_comparison_operator,
    _validate_metric_name,
    validate_binary_classification,
)

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from .core import OptimizationResult


def optimize_f1_binary(
    y_true: ArrayLike,
    y_score: ArrayLike,
    *,
    beta: float = 1.0,
    sample_weight: ArrayLike | None = None,
    comparison: str = ">",
) -> OptimizationResult:
    """Optimize F-beta score for binary classification using sort-and-scan.

    Uses the O(n log n) sort-and-scan algorithm exploiting the piecewise
    structure of F-beta metrics. This finds the exact optimal threshold.

    Args:
        y_true: True binary labels in {0, 1}. Shape: (n_samples,)
        y_score: Predicted probabilities for positive class in [0, 1]. Shape:
            (n_samples,)
        beta: F-beta parameter. beta=1 gives F1 score
        sample_weight: Sample weights. Shape: (n_samples,)
        comparison: Comparison operator for threshold. Must be ">" or ">="

    Returns:
        Result with optimal threshold, F-beta score, and predict function

    Examples:
        >>> y_true = [0, 1, 1, 0, 1]
        >>> y_score = [0.2, 0.8, 0.7, 0.3, 0.9]
        >>> result = optimize_f1_binary(y_true, y_score)
        >>> result.threshold
        0.5
        >>> result.score  # F1 score at optimal threshold
        0.8
    """
    # Import here to avoid circular imports
    from .piecewise import optimal_threshold_sortscan

    _validate_comparison_operator(comparison)
    y_true, y_score, sample_weight = validate_binary_classification(
        y_true, y_score, sample_weight, require_proba=True
    )

    from .metrics_core import fbeta_from_counts

    def fbeta_metric(tp, tn, fp, fn):
        return fbeta_from_counts(tp, tp + fp, tp + fn, beta)

    # Use sort-and-scan optimization
    result = optimal_threshold_sortscan(
        y_true,
        y_score,
        metric=fbeta_metric,
        sample_weight=sample_weight,
        inclusive=(comparison == ">="),
        require_proba=True,
        tolerance=1e-12,
    )

    return replace(result, metric=f"f{beta}_score" if beta != 1.0 else "f1_score")


def optimize_utility_binary(
    y_true: ArrayLike | None,
    y_score: ArrayLike,
    *,
    utility: dict[str, float],
    sample_weight: ArrayLike | None = None,
    comparison: str = ">",
) -> OptimizationResult:
    """Optimize binary classification using utility/cost specification.

    Computes the Bayes-optimal threshold using the closed-form formula:
    τ* = (u_tn - u_fp) / [(u_tp - u_fn) + (u_tn - u_fp)]

    The cutoff is constant-time. Evaluating expected utility costs O(n).

    Args:
        y_true: True binary labels. Can be None for pure Bayes optimization. Shape:
            (n_samples,)
        y_score: Predicted probabilities for positive class in [0, 1]. Shape:
            (n_samples,)
        utility: Utility specification with keys "tp", "tn", "fp", "fn"
        sample_weight: Sample weights (affects expected utility computation). Shape:
            (n_samples,)
        comparison: Positive decision rule, ">" or ">=".

    Returns:
        Result with optimal threshold, expected utility, and predict function

    Examples:
        >>> # FN costs 5x more than FP
        >>> utility = {"tp": 10, "tn": 1, "fp": -1, "fn": -5}
        >>> result = optimize_utility_binary(None, y_score, utility=utility)
        >>> result.threshold  # (u_tn - u_fp) / [(u_tp - u_fn) + (u_tn - u_fp)] = 2/17
        0.11764705882352941
    """
    from .bayes import BayesOptimal, UtilitySpec
    from .validation import normalize_binary_probabilities, validate_probabilities

    probabilities = validate_probabilities(
        normalize_binary_probabilities(np.asarray(y_score)), binary=True
    )
    optimizer = BayesOptimal(UtilitySpec.from_dict(utility))
    weights = None if sample_weight is None else np.asarray(sample_weight)
    return binary_decision(
        threshold=optimizer.compute_threshold(),
        score=optimizer.expected_utility(probabilities, weights),
        comparison=comparison,
        method="closed_form",
        metric="expected_utility",
        notes=["Expected utility assumes calibrated probabilities."],
    )


def optimize_metric_binary(
    y_true: ArrayLike,
    y_score: ArrayLike,
    *,
    metric: str = "f1",
    method: str = "auto",
    sample_weight: ArrayLike | None = None,
    comparison: str = ">",
    tolerance: float = 1e-10,
    require_proba: bool = True,
) -> OptimizationResult:
    """General binary metric optimization with automatic method selection.

    Automatically selects the best optimization algorithm based on metric
    properties and data characteristics.

    Args:
        y_true: True binary labels in {0, 1}. Shape: (n_samples,)
        y_score: Predicted probabilities for positive class in [0, 1]. Shape:
            (n_samples,)
        metric: Metric to optimize ("f1", "precision", "recall", "accuracy", etc.)
        method: Optimization method:
            - "auto": Automatically select best method
            - "sort_scan": O(n log n) sort-and-scan (exact for piecewise metrics)
            - "minimize": Scipy optimization
            - "gradient": Simple gradient ascent
        sample_weight: Sample weights. Shape: (n_samples,)
        comparison: Comparison operator for threshold. Must be ">" or ">="
        tolerance: Numerical tolerance for optimization
        require_proba: Restrict scores to probabilities for the sorted scan.

    Returns:
        Result with optimal threshold, metric score, and predict function

    Raises:
        ValueError: If method is unknown or not supported.

    Examples:
        >>> result = optimize_metric_binary(y_true, y_score, metric="precision")
        >>> result = optimize_metric_binary(
        ...     y_true, y_score, metric="f1", method="sort_scan"
        ... )
    """
    from .optimize import optimize_gradient, optimize_scipy
    from .piecewise import optimal_threshold_sortscan

    # Validate before dispatch: the SciPy path indexes METRICS directly, and
    # the scan paths read only comparison == ">=", so a typo would otherwise
    # raise KeyError or silently become ">".
    _validate_metric_name(metric)
    _validate_comparison_operator(comparison)

    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    if sample_weight is not None:
        sample_weight = np.asarray(sample_weight)

    # Method selection
    if method == "auto":
        method, _ = select_method_with_explanation(Task.BINARY, metric, len(y_true))

    if not require_proba and method != "sort_scan":
        raise ValueError('Unbounded scores require method="sort_scan"')

    match method:
        case "sort_scan":
            return optimal_threshold_sortscan(
                y_true,
                y_score,
                metric=metric,
                sample_weight=sample_weight,
                inclusive=(comparison == ">="),
                require_proba=require_proba,
                tolerance=tolerance,
            )
        case "minimize":
            return optimize_scipy(  # preen: allow-dropped-arg
                y_true,
                y_score,
                metric,
                sample_weight,
                comparison,
                tol=tolerance,
            )
        case "gradient":
            return optimize_gradient(
                y_true,
                y_score,
                metric,
                sample_weight,
                comparison,
                tol=tolerance,
            )
        case _:
            raise ValueError(f"Invalid optimization method: {method}")


__all__ = [
    "optimize_f1_binary",
    "optimize_metric_binary",
    "optimize_utility_binary",
]
