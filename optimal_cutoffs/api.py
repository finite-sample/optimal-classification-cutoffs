"""Main API for threshold optimization.

Two canonical functions:
- optimize_thresholds(): For threshold-based optimization
- optimize_decisions(): For cost-matrix based decisions (no thresholds)
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from .core import (
    Average,
    OptimizationResult,
    Task,
    select_average_with_explanation,
    select_method_with_explanation,
)
from .validation import observed_labels, resolve_task

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import ArrayLike, NDArray


def optimize_thresholds(
    y_true: ArrayLike,
    y_score: ArrayLike,
    *,
    metric: str = "f1",
    task: Task = Task.AUTO,
    average: Average = Average.AUTO,
    method: str = "auto",
    mode: str = "empirical",
    sample_weight: ArrayLike | None = None,
    utility: Mapping[str, float | int] | None = None,
    fp_costs: ArrayLike | None = None,
    fn_costs: ArrayLike | None = None,
    comparison: str = ">",
    tolerance: float = 1e-10,
    **kwargs,
) -> OptimizationResult:
    """Find optimal thresholds for classification problems.

    This is THE canonical entry point for threshold optimization.
    Auto-detects problem type and selects appropriate algorithms.

    Args:
        y_true: True labels, or None for expected or Bayes decisions.
            Empirical multiclass fits accept class indices or a binary matrix
            with exactly one positive per row.
        y_score: Predicted scores/probabilities
            - Binary: 1D array of scores
            - Multiclass: 2D array (n_samples, n_classes)
            - Multilabel: 2D array (n_samples, n_labels)
        metric: Metric to optimize ("f1", "precision", "recall", "accuracy", etc.)
        task: Problem type. AUTO infers from data shape and probability sums.
        average: Averaging strategy for multiclass/multilabel. AUTO selects sensible
            default.
        method: For expected multiclass macro or support-weighted F-beta,
            "auto" enumerates small cutoff grids and uses coordinate ascent on
            larger ones. "exact" requires enumeration, "coord_ascent" forces
            local search and "independent" fits one-vs-rest cutoffs. Multiclass
            prediction always returns one winner. Check result.rule for the
            decision rule and result.method for the fitting strategy.
        mode: "empirical" uses labels. "expected" optimizes F-beta from expected
            counts. "bayes" uses a utility or class costs. The latter two assume
            calibrated probabilities. Binary utility also overrides empirical F1.
        sample_weight: Sample weights
        utility: Utility specification for binary Bayes optimization with keys "tp",
            "tn", "fp", "fn".
            Required when mode="bayes" for binary classification.
        fp_costs: Per-class false positive costs for multiclass Bayes optimization.
            Required when mode="bayes" for multiclass classification.
        fn_costs: Per-class false negative costs for multiclass Bayes optimization.
            Required when mode="bayes" for multiclass classification.
        comparison: Use ">" or ">=" for cutoff eligibility. Empirical multiclass
            F1 with macro or weighted averaging uses largest margins by default.
            Choose method="independent" to compare scores with inclusive cutoffs.
        tolerance: Numerical tolerance for optimization.
        **kwargs: Additional keyword arguments passed to optimization algorithms.

    Returns:
        Result with .thresholds, .predict(), and explanation of auto-selections

    Raises:
        TypeError: If 'bayes' is passed as a keyword argument (deprecated).
        ValueError: If mode='bayes' requires utility parameter but none provided.
            If comparison operator is not '>' or '>='.
            If mode='expected' with unsupported metric.
            If method is deprecated ('dinkelbach', 'smart_brute').
            If unknown metric name is provided.
            If y_true required for empirical mode but not provided.

    Examples:
        >>> # Binary classification - simple case
        >>> result = optimize_thresholds(y_true, y_scores, metric="f1")
        >>> print(f"Optimal threshold: {result.threshold}")

        >>> # Multiclass classification
        >>> result = optimize_thresholds(y_true, y_probs, metric="f1")
        >>> print(f"Per-class thresholds: {result.thresholds}")
        >>> print(f"Task inferred as: {result.task.value}")

        >>> # Explicit control when needed
        >>> result = optimize_thresholds(
        ...     y_true, y_probs,
        ...     metric="precision",
        ...     task=Task.MULTICLASS,
        ...     average=Average.MACRO
        ... )
    """
    # Early validation for mode-specific requirements
    # Bayes mode requires either 'utility' (binary) or 'fp_costs'/'fn_costs'
    # (multiclass)
    if mode == "bayes":
        has_utility = utility is not None
        has_costs = fp_costs is not None and fn_costs is not None
        if not has_utility and not has_costs:
            raise ValueError(
                "mode='bayes' requires 'utility' (binary) or 'fp_costs'/'fn_costs' "
                "(multiclass)"
            )

    # Check for deprecated parameters
    if "bayes" in kwargs:
        raise TypeError(
            "optimize_thresholds() got an unexpected keyword argument 'bayes'"
        )

    # Validate comparison operator
    if comparison not in [">", ">="]:
        raise ValueError(
            f"Invalid comparison operator: {comparison}. Must be '>' or '>='"
        )

    # Validate expected mode requirements
    if mode == "expected" and metric not in ["f1", "fbeta"]:
        raise ValueError("mode='expected' currently supports F-beta only")

    # Handle deprecated method mappings
    method_mappings = {
        "unique_scan": "sort_scan",  # Map deprecated unique_scan to sort_scan
    }
    if method in method_mappings:
        method = method_mappings[method]

    # Validate deprecated/invalid methods
    deprecated_methods = [
        "dinkelbach",
        "smart_brute",
    ]  # Reject these deprecated methods
    if method in deprecated_methods:
        raise ValueError(f"Invalid optimization method: '{method}' is deprecated")

    # Validate metric exists
    from .metrics_core import METRICS

    if metric not in METRICS and not (mode == "expected" and metric == "fbeta"):
        raise ValueError(
            f"Unknown metric: '{metric}'. Available metrics: {list(METRICS.keys())}"
        )

    # Convert string parameters to proper enums
    if isinstance(average, str):
        average = Average(average.lower())

    if mode not in {"empirical", "expected", "bayes"}:
        raise ValueError(f"Unknown mode: {mode}")
    if mode == "empirical" and y_true is None:
        raise ValueError("y_true required for empirical optimization")
    y_score = np.asarray(y_score)
    labels = None if y_true is None else np.asarray(y_true)

    if sample_weight is not None:
        sample_weight = np.asarray(sample_weight)

    inferred_task, all_notes, all_warnings = resolve_task(task, labels, y_score)
    # Solvers already validate vectors. Only the public interface also accepts
    # one-hot targets, just as cross-validation does.
    if (
        mode == "empirical"
        and inferred_task == Task.MULTICLASS
        and labels is not None
        and labels.ndim == 2
    ):
        labels = observed_labels(inferred_task, labels, y_score)

    match average:
        case _ if inferred_task == Task.BINARY or mode == "bayes":
            inferred_average = Average.NONE
        case Average.AUTO if (
            inferred_task == Task.MULTICLASS
            and mode == "empirical"
            and method == "micro"
        ):
            inferred_average = Average.MICRO
            all_notes.append("Using micro averaging for the shared-cutoff method")
        case Average.AUTO:
            inferred_average, avg_notes = select_average_with_explanation(
                inferred_task, metric
            )
            all_notes.extend(avg_notes)
        case _:
            inferred_average = average
            all_notes.append(f"Using explicit averaging: {average.value}")

    # Label-free objectives choose their own solver and supply its metadata.
    if mode == "expected":
        if utility is not None:
            raise ValueError("Use mode='bayes' for utility optimization")
        from .expected import expected_fbeta

        result = expected_fbeta(
            y_score,
            task=inferred_task,
            method=method,
            y_true=labels,
            average=inferred_average,
            sample_weight=sample_weight,
            comparison=comparison,
            **kwargs,
        )
    elif inferred_task == Task.BINARY and (utility is not None or mode == "bayes"):
        from .binary import optimize_utility_binary

        if utility is None:
            raise ValueError("Binary Bayes mode requires utility")
        result = optimize_utility_binary(
            labels,
            y_score,
            utility=dict(utility),
            sample_weight=sample_weight,
            comparison=comparison,
        )
    elif mode == "bayes":
        from .bayes_core import bayes_thresholds_from_costs

        if inferred_task != Task.MULTICLASS or fp_costs is None or fn_costs is None:
            raise ValueError("Multiclass Bayes mode requires 'fp_costs' and 'fn_costs'")
        result = bayes_thresholds_from_costs(
            np.asarray(fp_costs),
            np.asarray(fn_costs),
            probabilities=y_score,
            sample_weight=sample_weight,
        )
    else:
        result = _empirical_thresholds(
            np.asarray(labels),
            y_score,
            inferred_task,
            inferred_average,
            metric,
            method,
            sample_weight,
            comparison,
            tolerance,
            **kwargs,
        )
    details = result.diagnostics
    if inferred_task == Task.BINARY:
        details = dict(details or {})
        details["n_obs"] = len(y_score)
        if sample_weight is not None or "k_realized" not in details:
            chosen = result.predict(y_score)
            details["k_realized"] = int(chosen.sum())
            if sample_weight is not None:
                weights = np.asarray(sample_weight, dtype=float)
                details["total_weight"] = float(weights.sum())
                details["positive_weight"] = float(weights @ chosen)
    return replace(
        result,
        notes=all_notes + result.notes,
        warnings=all_warnings + result.warnings,
        diagnostics=details,
    )


def _empirical_thresholds(
    y_true: NDArray,
    y_score: NDArray,
    inferred_task: Task,
    inferred_average: Average,
    metric: str,
    method: str,
    sample_weight: NDArray | None,
    comparison: str,
    tolerance: float,
    **kwargs,
) -> OptimizationResult:
    """Select a search method only when optimizing against observed labels."""
    if method == "auto":
        method, notes = select_method_with_explanation(
            inferred_task,
            metric,
            len(y_true),
            average=inferred_average,
        )
    else:
        notes = [f"Using explicit method: {method}"]

    if inferred_task == Task.BINARY:
        from .binary import optimize_metric_binary as solver
    elif inferred_task == Task.MULTICLASS:
        from .multiclass import _fit_multiclass as solver

        kwargs["average"] = inferred_average
    else:
        from .multilabel import optimize_multilabel as solver

        kwargs["average"] = inferred_average.value

    result = solver(
        y_true,
        y_score,
        metric=metric,
        method=method,
        sample_weight=sample_weight,
        comparison=comparison,
        tolerance=tolerance,
        **kwargs,
    )
    if inferred_task == Task.BINARY:
        # In particular, keep the real method after a SciPy fallback.
        return replace(result, notes=notes + result.notes)
    return replace(
        result,
        method=method,
        average=inferred_average,
        metric=metric,
        notes=notes + result.notes,
    )


def optimize_decisions(
    y_score: ArrayLike,
    cost_matrix: ArrayLike,
    **kwargs,
) -> OptimizationResult:
    """Find optimal decisions using cost matrix (no thresholds).

    For problems where thresholds aren't the right abstraction.
    Uses Bayes-optimal decision rule: argmin_action E[cost | probabilities].

    Args:
        y_score: Predicted probabilities (n_samples, n_classes)
        cost_matrix: Cost matrix (n_classes, n_actions) or (n_classes, n_classes)
            cost_matrix[i, j] = cost of predicting action j when true class is i
        **kwargs: Additional keyword arguments passed to the Bayes optimal decision
            function.

    Returns:
        Result with .predict(), mean expected cost and an empty threshold array.

    Examples:
        >>> # Cost matrix: rows=true class, cols=predicted class
        >>> costs = [[0, 1, 10], [5, 0, 1], [50, 10, 0]]  # FN costs 5x more than FP
        >>> result = optimize_decisions(y_probs, costs)
        >>> y_pred = result.predict(y_probs_test)
    """
    from .bayes_core import bayes_optimal_decisions

    return bayes_optimal_decisions(
        np.asarray(y_score), cost_matrix=np.asarray(cost_matrix), **kwargs
    )
