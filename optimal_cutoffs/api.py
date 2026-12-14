"""Main API for threshold optimization.

Two canonical functions:
- optimize_thresholds(): For threshold-based optimization
- optimize_decisions(): For cost-matrix based decisions (no thresholds)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .core import (
    Average,
    OptimizationResult,
    Task,
    infer_task_with_explanation,
    select_average_with_explanation,
    select_method_with_explanation,
)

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
        comparison: Comparison operator for threshold. Must be ">" or ">=".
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
    if isinstance(task, str):
        task = Task(task.lower())
    if isinstance(average, str):
        average = Average(average.lower())

    if mode not in {"empirical", "expected", "bayes"}:
        raise ValueError(f"Unknown mode: {mode}")
    if mode == "empirical" and y_true is None:
        raise ValueError("y_true required for empirical optimization")
    y_score = np.asarray(y_score)
    if y_true is not None:
        y_true = np.asarray(y_true)

    if sample_weight is not None:
        sample_weight = np.asarray(sample_weight)

    # Track all notes and warnings for explainability
    all_notes = []
    all_warnings = []

    match task:
        case Task.AUTO:
            inferred_task, task_notes, task_warnings = infer_task_with_explanation(
                y_true, y_score
            )
            all_notes.extend(task_notes)
            all_warnings.extend(task_warnings)
        case _:
            inferred_task = task
            all_notes.append(f"Using explicit task: {task.value}")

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
            y_true=y_true,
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
            y_true,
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
            np.asarray(y_true),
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
    result.notes = all_notes + result.notes
    result.warnings = all_warnings + result.warnings
    if inferred_task == Task.BINARY:
        details = result.diagnostics or {}
        details["n_obs"] = len(y_score)
        if sample_weight is not None or "k_realized" not in details:
            chosen = result.predict(y_score)
            details["k_realized"] = int(chosen.sum())
            if sample_weight is not None:
                weights = np.asarray(sample_weight, dtype=float)
                details["total_weight"] = float(weights.sum())
                details["positive_weight"] = float(weights @ chosen)
        result.diagnostics = details
    return result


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
    all_notes = []

    if method == "auto":
        n_samples = len(y_true)
        inferred_method, method_notes = select_method_with_explanation(
            inferred_task,
            metric,
            n_samples,
            average=inferred_average,
        )
        all_notes.extend(method_notes)
    else:
        inferred_method = method
        all_notes.append(f"Using explicit method: {method}")

    final_method = inferred_method
    if (
        method == "auto"
        and inferred_method == "coord_ascent"
        and inferred_task == Task.MULTICLASS
        and comparison == ">="
    ):
        # Auto-selected coord_ascent but comparison=">=" provided, fall back to
        # independent
        final_method = "independent"
        all_notes.append(
            "Switched from coord_ascent to independent due to comparison='>=' "
            "requirement"
        )

    if inferred_task == Task.BINARY:
        from .binary import optimize_metric_binary

        result = optimize_metric_binary(
            y_true,
            y_score,
            metric=metric,
            method=final_method,
            sample_weight=sample_weight,
            comparison=comparison,
            tolerance=tolerance,
            **kwargs,
        )
    else:
        solver = (
            _optimize_multiclass
            if inferred_task == Task.MULTICLASS
            else _optimize_multilabel
        )
        result = solver(
            y_true,
            y_score,
            metric=metric,
            average=inferred_average,
            method=final_method,
            sample_weight=sample_weight,
            comparison=comparison,
            tolerance=tolerance,
            **kwargs,
        )
        result.task = inferred_task
        result.method = final_method
        result.average = inferred_average
        result.metric = metric
    result.notes = all_notes + result.notes

    return result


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


def _optimize_multiclass(
    y_true: NDArray,
    y_score: NDArray,
    *,
    metric: str,
    average: Average,
    method: str,
    sample_weight: NDArray | None = None,
    comparison: str = ">",
    tolerance: float = 1e-10,
    **kwargs,
) -> OptimizationResult:
    """Route multiclass optimization to appropriate algorithm."""
    # Empirical mode
    if average == Average.MICRO:
        if method not in {"micro", "sort_scan", "minimize"}:
            raise ValueError("Micro averaging requires a shared-cutoff method")
        from .multiclass import optimize_micro_multiclass

        return optimize_micro_multiclass(
            y_true,
            y_score,
            metric=metric,
            method="auto" if method == "micro" else method,
            sample_weight=sample_weight,
            comparison=comparison,
            tolerance=tolerance,
            **kwargs,
        )

    class_average = "weighted" if average == Average.WEIGHTED else "macro"
    match method:
        case "coord_ascent":
            # coord_ascent only supports ">" comparison
            if comparison == ">=":
                raise NotImplementedError("'>' is required for coord_ascent method")
            from .multiclass import optimize_ovr_margin

            return optimize_ovr_margin(
                y_true,
                y_score,
                metric=metric,
                average=class_average,
                sample_weight=sample_weight,
                comparison=comparison,
                tolerance=tolerance,
                **kwargs,
            )

        case "independent" | "sort_scan" | "minimize":
            from .multiclass import optimize_ovr_independent

            return optimize_ovr_independent(
                y_true,
                y_score,
                method="auto" if method == "independent" else method,
                metric=metric,
                average=class_average,
                sample_weight=sample_weight,
                comparison=comparison,
                tolerance=tolerance,
                **kwargs,
            )

        case "micro":
            raise ValueError("The multiclass micro method requires average='micro'")
        case _:
            raise ValueError(
                f"Invalid optimization method: '{method}' is not supported for "
                f"multiclass classification"
            )


def _optimize_multilabel(
    y_true: NDArray,
    y_score: NDArray,
    *,
    metric: str,
    average: Average,
    method: str,
    sample_weight: NDArray | None = None,
    comparison: str = ">",
    tolerance: float = 1e-10,
    **kwargs,
) -> OptimizationResult:
    """Route multilabel optimization to appropriate algorithm."""
    # Empirical mode
    match (method, average):
        case ("independent", Average.MACRO):
            from .multilabel import optimize_macro_multilabel

            return optimize_macro_multilabel(
                y_true,
                y_score,
                metric=metric,
                sample_weight=sample_weight,
                comparison=comparison,
                tolerance=tolerance,
                **kwargs,
            )

        case ("coordinate_ascent", Average.MICRO):
            from .multilabel import optimize_micro_multilabel

            return optimize_micro_multilabel(
                y_true,
                y_score,
                metric=metric,
                sample_weight=sample_weight,
                comparison=comparison,
                tolerance=tolerance,
                **kwargs,
            )

        case _:
            # Fallback to general multilabel router
            from .multilabel import optimize_multilabel

            return optimize_multilabel(
                y_true,
                y_score,
                metric=metric,
                average=average.value,
                sample_weight=sample_weight,
                comparison=comparison,
                tolerance=tolerance,
                **kwargs,
            )
