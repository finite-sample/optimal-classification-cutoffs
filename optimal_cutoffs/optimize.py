"""Unified threshold optimization for binary and multiclass classification.

This module consolidates all threshold optimization functionality into a single,
streamlined interface. It includes high-performance Numba kernels, multiple
optimization algorithms, and support for both binary and multiclass problems.

Key features:
- Fast Numba kernels with Python fallbacks
- Binary and multiclass threshold optimization
- Multiple algorithms: sort-scan, scipy, gradient, coordinate ascent
- Sample weight support (including in coordinate ascent)
- Direct functional API without over-engineered abstractions
"""

from __future__ import annotations

import logging
from dataclasses import replace

import numpy as np
from scipy import optimize

from .core import Average, OptimizationResult, Task, binary_decision
from .numba_utils import jit, numba_with_fallback
from .validation import validate_binary_classification

logger = logging.getLogger(__name__)

# ============================================================================
# Data Validation
# ============================================================================


# Removed validate_binary_data - use validate_binary_classification from validation.py
# instead


# ============================================================================
# Fast Kernels (Unified with auto-fallback)
# ============================================================================


@numba_with_fallback(nopython=True, cache=True)
def compute_confusion_matrix_weighted(
    labels: np.ndarray, predictions: np.ndarray, weights: np.ndarray | None
) -> tuple[float, float, float, float]:
    """Compute weighted confusion matrix elements (serial, race-free)."""
    tp = 0.0
    tn = 0.0
    fp = 0.0
    fn = 0.0
    n = labels.shape[0]

    if weights is None:
        for i in range(n):
            if labels[i] == 1:
                if predictions[i]:
                    tp += 1.0
                else:
                    fn += 1.0
            else:
                if predictions[i]:
                    fp += 1.0
                else:
                    tn += 1.0
    else:
        for i in range(n):
            w = weights[i]
            if labels[i] == 1:
                if predictions[i]:
                    tp += w
                else:
                    fn += w
            else:
                if predictions[i]:
                    fp += w
                else:
                    tn += w

    return tp, tn, fp, fn


# ============================================================================
# Fast Kernels (Numba JIT-compiled)
# ============================================================================


@jit(nopython=True, fastmath=True, cache=True)
def _average_f1(
    tp: np.ndarray, fp: np.ndarray, support: np.ndarray, class_weights: np.ndarray
) -> float:
    """Average per-class F1 using normalized weights (FN = support - TP)."""
    f1_sum = 0.0
    k = tp.shape[0]
    for c in range(k):
        fn = support[c] - tp[c]
        denom = 2.0 * tp[c] + fp[c] + fn
        if denom > 0.0:
            f1_sum += class_weights[c] * (2.0 * tp[c] / denom)
    return f1_sum


@jit(nopython=True, fastmath=True, cache=True)
def coordinate_ascent_kernel(
    y_true: np.ndarray,
    probs: np.ndarray,
    weights: np.ndarray,
    max_iter: int,
    tol: float,
    support_weighted: bool = False,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Coordinate ascent for multiclass macro or support-weighted F1.

    Predict via argmax over (p - tau). We iteratively adjust one class's
    threshold at a time by scanning the implied breakpoints for that class.

    Note: weights must be a valid array (use np.ones for uniform weights).
    """
    n, k = probs.shape
    thresholds = np.zeros(k, dtype=np.float64)
    history = np.zeros(max_iter, dtype=np.float64)

    # Per-class weighted supports (sum of weights for true label == c)
    support = np.zeros(k, dtype=np.float64)
    for i in range(n):
        support[y_true[i]] += weights[i]

    class_weights = support / support.sum() if support_weighted else np.full(k, 1.0 / k)

    # Initialize by assigning every sample to its current best class
    tp = np.zeros(k, dtype=np.float64)
    fp = np.zeros(k, dtype=np.float64)
    for i in range(n):
        w = weights[i]
        pred = 0
        best = probs[i, 0] - thresholds[0]
        for j in range(1, k):
            val = probs[i, j] - thresholds[j]
            if val > best:
                best = val
                pred = j
        if y_true[i] == pred:
            tp[pred] += w
        else:
            fp[pred] += w

    best_score = _average_f1(tp, fp, support, class_weights)
    no_improve_rounds = 0

    for it in range(max_iter):
        improved_any = False

        for c in range(k):
            # For every i, compute breakpoint b_i = p_ic - max_{j!=c}(p_ij - tau_j)
            breakpoints = np.empty(n, dtype=np.float64)
            alternatives = np.empty(n, dtype=np.int32)

            for i in range(n):
                max_other = -1e308
                max_other_idx = -1
                for j in range(k):
                    if j != c:
                        v = probs[i, j] - thresholds[j]
                        if v > max_other:
                            max_other = v
                            max_other_idx = j
                breakpoints[i] = probs[i, c] - max_other
                alternatives[i] = max_other_idx

            order = np.argsort(-breakpoints)

            # Baseline: everyone currently assigned to alternatives
            tp_cand = np.zeros(k, dtype=np.float64)
            fp_cand = np.zeros(k, dtype=np.float64)
            for i in range(n):
                w = weights[i]
                pred = alternatives[i]
                if y_true[i] == pred:
                    tp_cand[pred] += w
                else:
                    fp_cand[pred] += w

            # Above the highest breakpoint everyone takes their alternative.
            current_best = _average_f1(tp_cand, fp_cand, support, class_weights)
            new_threshold = breakpoints[order[0]] + 1.0
            start = 0
            while start < n:
                cut = breakpoints[order[start]]
                end = start + 1
                while end < n and breakpoints[order[end]] == cut:
                    end += 1

                # At equality argmax chooses the lowest class index. Just below
                # the breakpoint, the entire group chooses c. Other splits of
                # equal breakpoints cannot be realized by a scalar threshold.
                for at_equality in (True, False):
                    moved = 0
                    for rank in range(start, end):
                        idx = order[rank]
                        old_pred = alternatives[idx]
                        if (c < old_pred) != at_equality:
                            continue
                        moved += 1
                        w = weights[idx]
                        if y_true[idx] == old_pred:
                            tp_cand[old_pred] -= w
                        else:
                            fp_cand[old_pred] -= w
                        if y_true[idx] == c:
                            tp_cand[c] += w
                        else:
                            fp_cand[c] += w

                    if at_equality and (moved == 0 or moved == end - start):
                        continue
                    score = _average_f1(tp_cand, fp_cand, support, class_weights)
                    if score > current_best:
                        current_best = score
                        if at_equality:
                            new_threshold = cut
                        elif end < n:
                            new_threshold = (cut + breakpoints[order[end]]) * 0.5
                        else:
                            new_threshold = cut - 1.0
                start = end

            if current_best > best_score + tol:
                # Re-evaluate the actual floating-point margin rule before
                # accepting a move. A rounded boundary can change a tied decision.
                previous_threshold = thresholds[c]
                thresholds[c] = new_threshold
                tp[:] = 0.0
                fp[:] = 0.0
                for i in range(n):
                    w = weights[i]
                    pred = 0
                    best = probs[i, 0] - thresholds[0]
                    for j in range(1, k):
                        val = probs[i, j] - thresholds[j]
                        if val > best:
                            best = val
                            pred = j
                    if y_true[i] == pred:
                        tp[pred] += w
                    else:
                        fp[pred] += w

                attained = _average_f1(tp, fp, support, class_weights)
                if attained > best_score + tol:
                    best_score = attained
                    improved_any = True
                else:
                    thresholds[c] = previous_threshold

        history[it] = best_score

        if not improved_any:
            no_improve_rounds += 1
            if no_improve_rounds >= 2:
                return thresholds, best_score, history[: it + 1]
        else:
            no_improve_rounds = 0

    return thresholds, best_score, history


# ============================================================================
# Binary Optimization Algorithms
# ============================================================================


def _probability_cut(threshold: float) -> float:
    """Use the adjacent float64 cut for thresholds outside the probability range."""
    return float(
        np.clip(threshold, np.nextafter(0.0, -np.inf), np.nextafter(1.0, np.inf))
    )


def optimize_sort_scan(
    labels: np.ndarray,
    scores: np.ndarray,
    metric: str,
    weights: np.ndarray | None = None,
    operator: str = ">=",
    tolerance: float = 1e-10,
) -> OptimizationResult:
    """Sort-and-scan optimization for piecewise-constant metrics."""
    from .piecewise import optimal_threshold_sortscan

    return optimal_threshold_sortscan(
        labels,
        scores,
        metric,
        sample_weight=weights,
        inclusive=operator == ">=",
        tolerance=tolerance,
    )


def optimize_scipy(
    labels: np.ndarray,
    scores: np.ndarray,
    metric: str,
    weights: np.ndarray | None = None,
    operator: str = ">=",
    method: str = "bounded",
    tol: float = 1e-6,
) -> OptimizationResult:
    """Scipy-based optimization for smooth metrics."""
    logger.debug("Using scipy optimization (%s) for %s metric", method, metric)
    labels, scores, weights = validate_binary_classification(labels, scores, weights)

    from .metrics_core import METRICS

    # All metric functions now available through registry
    info = METRICS[metric]
    metric_fn = info.fn
    direction = 1 if info.maximize else -1

    def objective(threshold: float) -> float:
        preds = (scores >= threshold) if operator == ">=" else (scores > threshold)
        tp, tn, fp, fn = compute_confusion_matrix_weighted(labels, preds, weights)
        score = float(metric_fn(tp, tn, fp, fn))
        return -direction * score

    eps = 1e-10  # default tolerance for boundary conditions
    score_min, score_max = float(np.min(scores)), float(np.max(scores))
    bounds = (score_min - eps, score_max + eps)

    try:
        result = optimize.minimize_scalar(
            objective, bounds=bounds, method=method, options={"xatol": tol}
        )
        # scipy's OptimizeResult is typed as a bare object in its stubs.
        success = result.success  # pyright: ignore[reportAttributeAccessIssue]
        if not success:
            raise RuntimeError("SciPy did not converge")
        cut = result.x  # pyright: ignore[reportAttributeAccessIssue]
        optimal_threshold = _probability_cut(cut)
        optimal_score = -direction * objective(optimal_threshold)
    except Exception:
        logger.warning("Scipy optimization failed, falling back to sort_scan")
        fallback = optimize_sort_scan(
            labels, scores, metric, weights, operator, tolerance=tol
        )
        return replace(
            fallback,
            warnings=[
                *fallback.warnings,
                "SciPy optimization failed. Used sort_scan instead.",
            ],
            diagnostics={**(fallback.diagnostics or {}), "fallback_from": "minimize"},
        )

    return binary_decision(
        threshold=float(optimal_threshold),
        score=float(optimal_score),
        method="minimize",
        comparison=operator,
        metric=metric,
    )


def optimize_gradient(
    labels: np.ndarray,
    scores: np.ndarray,
    metric: str,
    weights: np.ndarray | None = None,
    operator: str = ">=",
    learning_rate: float = 0.01,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> OptimizationResult:
    """Simple gradient ascent optimization (use for smooth metrics)."""
    logger.debug(
        "Using gradient optimization for %s metric (max_iter=%d)", metric, max_iter
    )
    labels, scores, weights = validate_binary_classification(labels, scores, weights)

    from .metrics_core import METRICS, is_piecewise_metric

    # All metric functions now available through registry
    info = METRICS[metric]
    metric_fn = info.fn
    direction = 1 if info.maximize else -1

    if is_piecewise_metric(metric):
        logger.warning(
            "Gradient optimization is ineffective for piecewise-constant metrics. "
            "Use sort_scan instead."
        )

    threshold = float(np.median(scores))

    def evaluate_metric(t: float) -> float:
        preds = (scores >= t) if operator == ">=" else (scores > t)
        tp, tn, fp, fn = compute_confusion_matrix_weighted(labels, preds, weights)
        return float(metric_fn(tp, tn, fp, fn))

    # Natural bounds from the score distribution
    lo = float(np.min(scores)) - 1e-10
    hi = float(np.max(scores)) + 1e-10

    best = direction * evaluate_metric(threshold)
    for _ in range(max_iter):
        h = 1e-8
        left = direction * evaluate_metric(threshold - h)
        right = direction * evaluate_metric(threshold + h)
        grad = (right - left) / (2.0 * h)
        if abs(grad) < tol:
            break
        # A finite difference across a jump can overshoot the better neighbor.
        step = float(np.clip(threshold + learning_rate * grad, lo, hi))
        neighbor = float(np.clip(threshold + np.copysign(h, grad), lo, hi))
        value, candidate = max(
            (direction * evaluate_metric(t), t) for t in (step, neighbor)
        )
        if value <= best:
            break
        best, threshold = value, candidate

    threshold = _probability_cut(threshold)
    final_score = evaluate_metric(threshold)

    return binary_decision(
        threshold=float(threshold),
        score=float(final_score),
        method="gradient",
        comparison=operator,
        metric=metric,
    )


# ============================================================================
# Multiclass Optimization
# ============================================================================


def find_optimal_threshold_multiclass(
    true_labs: np.ndarray,
    pred_prob: np.ndarray,
    metric: str = "f1",
    method: str = "auto",
    average: Average | str = "macro",
    sample_weight: np.ndarray | None = None,
    comparison: str = ">",
    tolerance: float = 1e-10,
) -> OptimizationResult:
    """Fit independent cutoffs by default, or one shared cutoff for micro."""
    from .api import optimize_thresholds

    # This entry point defaults to independent decisions even for macro F1.
    if isinstance(average, Average):
        average = average.value
    if method == "auto" and average.lower() != "micro":
        method = "independent"
    return optimize_thresholds(
        true_labs,
        pred_prob,
        task=Task.MULTICLASS,
        metric=metric,
        method="minimize" if method == "scipy" else method,
        average=average,
        sample_weight=sample_weight,
        comparison=comparison,
        tolerance=tolerance,
    )


def find_optimal_threshold(
    labels: np.ndarray,
    scores: np.ndarray,
    metric: str = "f1",
    weights: np.ndarray | None = None,
    strategy: str = "auto",
    operator: str = ">=",
    require_probability: bool = True,
    tolerance: float = 1e-10,
) -> OptimizationResult:
    """Simple functional interface for binary threshold optimization."""
    if require_probability:
        s = np.asarray(scores)
        if np.any((s < 0) | (s > 1)):
            raise ValueError("Scores must be in [0, 1] when require_probability=True")

    from .binary import optimize_metric_binary

    return optimize_metric_binary(
        labels,
        scores,
        metric=metric,
        sample_weight=weights,
        comparison=operator,
        method="minimize" if strategy == "scipy" else strategy,
        require_proba=require_probability,
        tolerance=tolerance,
    )
