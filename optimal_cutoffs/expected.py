"""Optimize expected metrics under calibrated probabilities.

F-beta uses a single sorted scan over attainable decisions. Other ratios
can use the general Dinkelbach optimizer.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from .core import Average, OptimizationResult, Task, binary_decision
from .metrics_core import fbeta_from_counts

if TYPE_CHECKING:
    from collections.abc import Callable

logger = logging.getLogger(__name__)

# ============================================================================
# Helper Functions
# ============================================================================


def _vectorize_threshold_function(
    scalar_fn: Callable[[float], float], candidates: np.ndarray
) -> np.ndarray:
    """Vectorize a scalar threshold function over candidate array.

    Args:
        scalar_fn: Function that takes a scalar threshold and returns a scalar value
        candidates: Array of threshold candidates to evaluate

    Returns:
        Array of function values for each candidate
    """
    candidates = np.asarray(candidates)
    if candidates.ndim == 0:
        return np.asarray(scalar_fn(float(candidates)))
    return np.array([scalar_fn(float(t)) for t in candidates])


# ============================================================================
# Core Algorithm - Single Dinkelbach implementation
# ============================================================================


def dinkelbach_optimize(
    probabilities: np.ndarray[Any, Any],
    numerator_fn: Callable[[float], float],
    denominator_fn: Callable[[float], float],
    max_iter: int = 100,
    tol: float = 1e-12,
) -> tuple[float, float]:
    """Core Dinkelbach algorithm for ratio optimization.

    Solves: max_t numerator(t) / denominator(t)

    Args:
        probabilities: Calibrated probabilities. Shape: (n,).
        numerator_fn: Computes numerator at given threshold
        denominator_fn: Computes denominator at given threshold
        max_iter: Maximum iterations
        tol: Convergence tolerance

    Returns:
        Optimal threshold
        score : float
        Optimal ratio value
    """
    # Sort probabilities once
    p = np.sort(probabilities)

    # Initial lambda and defaults for edge case where max_iter == 0
    lam = 0.5
    new_lam = lam
    converged = False
    best_t = 0.5  # Default threshold
    den = 1.0  # Default denominator to avoid unbound variable

    if max_iter == 0:
        # Handle edge case: return median threshold with initial lambda
        return float(np.median(p)), lam

    for iteration in range(max_iter):
        # Vectorized grid search over unique probabilities
        candidates = np.unique(p)

        # Vectorize the objective function evaluation
        numerator_values = _vectorize_threshold_function(numerator_fn, candidates)
        denominator_values = _vectorize_threshold_function(denominator_fn, candidates)
        obj_values = numerator_values - lam * denominator_values

        # Find the best candidate
        best_idx = np.argmax(obj_values)
        best_t = candidates[best_idx]

        # Update lambda
        num = numerator_fn(best_t)
        den = denominator_fn(best_t)

        if den == 0:
            logger.warning(
                "Dinkelbach algorithm terminated early due to zero denominator "
                "(numerical instability) at iteration %d",
                iteration + 1,
            )
            break

        new_lam = num / den

        if abs(new_lam - lam) < tol:
            converged = True
            break

        lam = new_lam

    if not converged and den != 0:
        final_tolerance = abs(new_lam - lam)
        logger.warning(
            "Dinkelbach algorithm did not converge within %d iterations. "
            "Final tolerance: %.2e, target: %.2e",
            max_iter,
            final_tolerance,
            tol,
        )

    return float(best_t), float(lam)


# ============================================================================
# Metric-specific expected optimization
# ============================================================================


def dinkelbach_expected_fbeta_binary(
    y_score: np.ndarray[Any, Any],
    beta: float = 1.0,
    sample_weight: np.ndarray[Any, Any] | None = None,
    comparison: str = ">",
) -> OptimizationResult:
    """Expected F-beta optimization under calibration, in O(n log n).

    Args:
        y_score: Calibrated probabilities for positive class. Shape: (n,).
        beta: F-beta parameter
        sample_weight: Sample weights. Shape: (n,). Optional.
        comparison: Positive decision rule, ">" or ">=".

    Returns:
        Optimization result with threshold, score, and predict function

    """
    from .validation import (
        get_sample_weights,
        normalize_binary_probabilities,
        validate_probabilities,
    )

    p = validate_probabilities(
        normalize_binary_probabilities(np.asarray(y_score)), binary=True
    )
    w = get_sample_weights(sample_weight, len(p))

    # A threshold cannot split equal scores. Ignore zero mass when choosing
    # the boundary so an irrelevant observation cannot move the decision rule.
    active = np.flatnonzero(w > 0)
    order = active[np.argsort(p[active])[::-1]]
    values, weights = p[order], w[order]
    ends = np.flatnonzero(np.r_[values[:-1] != values[1:], True])
    true_positive = np.cumsum(values * weights)[ends]
    positive = np.cumsum(weights)[ends]
    scores = fbeta_from_counts(true_positive, positive, true_positive[-1], beta)
    best = int(np.argmax(scores))
    last = int(ends[best])
    if comparison == ">=":
        threshold = values[last]
    else:
        threshold = values[last + 1] if last + 1 < len(values) else 0.0
    return binary_decision(
        threshold=float(threshold),
        score=float(scores[best]),
        comparison=comparison,
        method="expected_sort_scan",
        metric=f"expected_f{beta:g}",
        notes=["Expected F-beta uses expected counts under calibrated probabilities."],
    )


def expected_precision(
    probabilities: np.ndarray[Any, Any], weights: np.ndarray[Any, Any] | None = None
) -> tuple[float, float]:
    """Expected precision optimization.

    Precision = TP / (TP + FP)
    """
    p = np.asarray(probabilities, dtype=np.float64)

    if weights is None:
        weights = np.ones_like(p)

    wp = weights * p
    w1mp = weights * (1 - p)

    def numerator(t):
        mask = p > t
        return np.sum(wp[mask])  # Expected TP

    def denominator(t):
        mask = p > t
        return np.sum(wp[mask]) + np.sum(w1mp[mask])  # Expected TP + FP

    return dinkelbach_optimize(p, numerator, denominator)


def expected_jaccard(
    probabilities: np.ndarray[Any, Any], weights: np.ndarray[Any, Any] | None = None
) -> tuple[float, float]:
    """Expected Jaccard/IoU optimization.

    Jaccard = TP / (TP + FP + FN)
    """
    p = np.asarray(probabilities, dtype=np.float64)

    if weights is None:
        weights = np.ones_like(p)

    wp = weights * p

    def numerator(t):
        mask = p > t
        return np.sum(wp[mask])  # Expected TP

    def denominator(t):
        # TP + FP + FN = all predicted positive + all actual positive - TP
        mask = p > t
        tp = np.sum(wp[mask])
        predicted_pos = np.sum(weights[mask])
        actual_pos = np.sum(wp)  # Total expected positives
        return predicted_pos + actual_pos - tp

    return dinkelbach_optimize(p, numerator, denominator)


# ============================================================================
# Multiclass/Multilabel wrapper
# ============================================================================


def dinkelbach_expected_fbeta_multilabel(
    y_score: np.ndarray[Any, Any],
    beta: float = 1.0,
    sample_weight: np.ndarray[Any, Any] | None = None,
    average: Literal["macro", "micro", "weighted"] = "macro",
    y_true: np.ndarray[Any, Any] | None = None,
    comparison: str = ">",
) -> OptimizationResult:
    """Expected F-beta optimization for multilabel/multiclass.

    Args:
        y_score: Class probabilities. Shape: (n_samples, n_classes).
        beta: F-beta parameter
        sample_weight: Sample weights. Shape: (n_samples,). Optional.
        average: Averaging strategy:
            - "macro": Per-class thresholds, unweighted mean
            - "micro": Single global threshold
            - "weighted": Per-class thresholds, weighted by true class frequencies
        y_true: Optional true labels for weighted averaging. Without labels, class
            weights use expected counts. Supply class indices or a label matrix.
        comparison: Positive decision rule, ">" or ">=".

    Returns:
        Results with 'thresholds' and 'score' keys

    """
    return expected_fbeta(
        y_score,
        task=Task.MULTILABEL,
        average=Average(average),
        beta=beta,
        sample_weight=sample_weight,
        comparison=comparison,
        y_true=None if y_true is None else np.asarray(y_true),
    )


def expected_fbeta(
    y_score: np.ndarray,
    *,
    task: Task,
    method: str = "auto",
    average: Average,
    beta: float = 1.0,
    sample_weight: np.ndarray | None = None,
    comparison: str = ">",
    y_true: np.ndarray | None = None,
) -> OptimizationResult:
    """Optimize expected counts per label or pooled across all labels."""
    from .validation import (
        _validate_comparison_operator,
        get_sample_weights,
        make_label_predictor,
        make_multiclass_predictor,
    )

    _validate_comparison_operator(comparison)
    joint = task == Task.MULTICLASS and average in (Average.MACRO, Average.WEIGHTED)
    if joint and method == "sort_scan":
        method = "independent"
    if not joint and method in ("coord_ascent", "exact"):
        raise ValueError(
            "Joint search requires expected multiclass macro or weighted F-beta"
        )
    if not joint and method not in ("auto", "sort_scan", "independent"):
        raise ValueError(
            f"Expected mode does not support {method!r} for this task. "
            "Choose auto, sort_scan or independent."
        )
    diagnostics = None
    strategy = "expected_sort_scan"
    if task == Task.BINARY:
        return dinkelbach_expected_fbeta_binary(
            y_score, beta, sample_weight, comparison
        )

    p = np.asarray(y_score, dtype=float)
    if p.ndim != 2 or not p.size:
        raise ValueError("Expected a nonempty 2D probability matrix")
    n, k = p.shape
    weights = get_sample_weights(sample_weight, n)
    actual = weights @ p
    support = np.ones(k)
    notes = ["Expected F-beta uses expected counts under calibrated probabilities."]
    if average == Average.MICRO:
        fit = dinkelbach_expected_fbeta_binary(
            p.ravel(), beta, np.repeat(weights, k), comparison
        )
        thresholds = np.full(k, fit.threshold)
    else:
        fits = [
            dinkelbach_expected_fbeta_binary(column, beta, weights, comparison)
            for column in p.T
        ]
        thresholds = np.array([fit.threshold for fit in fits])

        if average == Average.WEIGHTED:
            if y_true is None:
                support = actual
                notes.append("Class weights use expected positive counts.")
            elif y_true.shape == p.shape:
                support = weights @ y_true
            else:
                support = np.bincount(y_true, weights=weights, minlength=k)
            if (
                support.shape != (k,)
                or not np.all(np.isfinite(support))
                or np.any(support < 0)
            ):
                raise ValueError(
                    "Class support must be finite and nonnegative for each class"
                )
            if not np.any(support):
                raise ValueError("Weighted averaging requires positive class support")
        if joint:
            from .joint import joint_thresholds

            thresholds, strategy, diagnostics = joint_thresholds(
                p,
                weights,
                beta,
                comparison,
                support / support.sum(),
                thresholds,
                np.array([fit.score for fit in fits]),
                method,
            )

    if task == Task.MULTICLASS:
        predict = make_multiclass_predictor(thresholds, comparison)
        chosen = predict(p)[:, None] == np.arange(k)
        notes.append("Scores use final single-class predictions.")
    else:
        predict = make_label_predictor(thresholds, comparison)
        chosen = predict(p)

    # Single-class assignment can change the optimized binary decisions.
    tp = weights @ (p * chosen)
    predicted = weights @ chosen
    if average == Average.MICRO:
        scores = np.atleast_1d(
            fbeta_from_counts(tp.sum(), predicted.sum(), actual.sum(), beta)
        )
    else:
        scores = fbeta_from_counts(tp, predicted, actual, beta)
        if average == Average.WEIGHTED:
            scores = np.array([np.average(scores, weights=support)], dtype=np.float64)
    if diagnostics is not None:
        # Report gaps in the same floating-point arithmetic as the public score.
        score = float(np.mean(scores))
        bound = score if strategy == "exact" else max(score, diagnostics["upper_bound"])
        diagnostics.update(upper_bound=bound, gap_upper_bound=bound - score)
    return OptimizationResult(
        thresholds=thresholds,
        scores=scores,
        predict=predict,
        task=task,
        method=strategy,
        diagnostics=diagnostics,
        average=average,
        metric=f"expected_f{beta:g}",
        n_classes=k,
        notes=notes,
    )


def expected_optimize_multiclass(
    probabilities: np.ndarray[Any, Any],
    metric: str = "f1",
    average: Literal["macro", "micro", "weighted"] = "macro",
    weights: np.ndarray[Any, Any] | None = None,
    **metric_params,
) -> OptimizationResult:
    """Expected optimization for multiclass/multilabel.

    Args:
        probabilities: Class probabilities. Shape: (n_samples, n_classes).
        metric: Metric to optimize ("f1", "precision", "jaccard")
        average: Averaging strategy
        weights: Sample weights. Shape: (n_samples,). Optional.
        **metric_params: Additional parameters (e.g., beta for F-beta)

    Returns:
        Optimization result with thresholds, scores, and predict function

    Raises:
        ValueError: If probabilities are not 2D, or the metric is unsupported.
    """
    P = np.asarray(probabilities, dtype=np.float64)

    if P.ndim != 2:
        raise ValueError(f"Expected 2D probabilities, got shape {P.shape}")

    _n_samples, n_classes = P.shape

    if metric.lower() in {"f1", "fbeta"}:
        return expected_fbeta(
            P,
            task=Task.MULTICLASS,
            average=Average(average),
            sample_weight=weights,
            **metric_params,
        )
    if metric.lower() == "precision":
        metric_fn = expected_precision
    elif metric.lower() in {"jaccard", "iou"}:
        metric_fn = expected_jaccard
    else:
        raise ValueError(f"Unsupported metric: {metric}")

    from .validation import make_multiclass_predictor

    if average == "micro":
        flat_weights = np.repeat(weights, n_classes) if weights is not None else None
        threshold, score = metric_fn(P.ravel(), flat_weights)
        thresholds = np.full(n_classes, threshold)
        scores = np.full(n_classes, score)
    else:
        thresholds, scores = np.array([metric_fn(col, weights) for col in P.T]).T
        if average == "weighted":
            support = np.average(P, axis=0, weights=weights)
            scores = np.array([np.average(scores, weights=support)])
    return OptimizationResult(
        thresholds=thresholds,
        scores=scores,
        predict=make_multiclass_predictor(thresholds),
        task=Task.MULTICLASS,
        average=Average(average),
        method="dinkelbach",
        metric=f"expected_{metric}",
        n_classes=n_classes,
    )
