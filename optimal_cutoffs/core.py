"""Core types and result objects for threshold optimization.

Clean design focused on explainable auto-selection and consistent interfaces.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import TYPE_CHECKING, Any

import numpy as np
from frozendict import frozendict

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from numpy.typing import ArrayLike, NDArray


class Task(Enum):
    """Classification task types."""

    AUTO = "auto"
    BINARY = "binary"
    MULTICLASS = "multiclass"
    MULTILABEL = "multilabel"


class Average(Enum):
    """Metric averaging strategies."""

    AUTO = "auto"
    MACRO = "macro"
    MICRO = "micro"
    WEIGHTED = "weighted"
    NONE = "none"


@dataclass(frozen=True)
class FittedRule:
    """A fitted predictor whose identity is independent of its search algorithm."""

    name: str
    apply: Callable[[NDArray], NDArray] = field(repr=False)
    comparison: str | None = None

    def __call__(self, scores):
        """Apply this rule to new scores."""
        return self.apply(scores)


@dataclass(frozen=True)
class OptimizationResult:
    """Result from threshold optimization with explainable auto-selection."""

    # ============== CORE RESULT ==============
    thresholds: NDArray[np.float64]  # Always array: [0.5] or [0.3, 0.7, 0.4]
    scores: NDArray[np.float64]  # Corresponding metric values
    predict: Callable[[NDArray], NDArray] = field(repr=False)

    # ============== EXPLAINABLE AUTO-SELECTION ==============
    task: Task = Task.AUTO  # What was actually solved
    method: str = "auto"  # Algorithm actually used
    average: Average = Average.AUTO  # Averaging actually applied
    notes: list[str] = field(
        default_factory=list
    )  # ["Inferred multiclass from prob sums"]
    warnings: list[str] = field(
        default_factory=list
    )  # ["Expected mode needs calibrated probs"]

    # ============== METADATA ==============
    metric: str = "f1"
    n_classes: int = 2
    diagnostics: Mapping[str, Any] | None = field(default=None, repr=False)

    def __post_init__(self):
        """Keep the fitted values and predictor consistent after construction."""
        for name in ("thresholds", "scores"):
            values = np.asarray(getattr(self, name), dtype=np.float64)
            # A writable owner could undo setflags(write=False). Bytes cannot.
            snapshot = np.frombuffer(values.tobytes(), dtype=np.float64).reshape(
                values.shape
            )
            object.__setattr__(self, name, snapshot)
        if self.diagnostics is not None:
            object.__setattr__(self, "diagnostics", frozendict(self.diagnostics))

    def __deepcopy__(self, memo):
        """Rebuild immutable arrays and isolate editable annotations."""
        return replace(
            self,
            predict=deepcopy(self.predict, memo),
            notes=deepcopy(self.notes, memo),
            warnings=deepcopy(self.warnings, memo),
        )

    @property
    def rule(self) -> str:
        """Decision rule applied by predict, independent of how it was fitted."""
        return self.predict.name if isinstance(self.predict, FittedRule) else "custom"

    @property
    def threshold(self) -> float:
        """Binary threshold. Raises for multiclass."""
        match self.task:
            case Task.BINARY:
                return float(self.thresholds[0])
            case _:
                raise ValueError(f"Use .thresholds for {self.task.value} problems")

    @property
    def score(self) -> float:
        """Summary score (mean for multiclass)."""
        return float(np.mean(self.scores)) if self.scores.size else float("nan")

    def to_dict(self) -> dict[str, Any]:
        """Export decisions and aggregate diagnostics without the predictor."""
        diagnostics = dict(self.diagnostics or {})
        if "solver_methods" in diagnostics:
            diagnostics["solver_methods"] = list(diagnostics["solver_methods"])
        return {
            "task": self.task.value,
            "method": self.method,
            "rule": self.rule,
            "comparison": getattr(self.predict, "comparison", None),
            "average": self.average.value,
            "metric": self.metric,
            "n_classes": self.n_classes,
            "thresholds": self.thresholds.tolist(),
            "scores": self.scores.tolist(),
            "score": self.score if self.scores.size else None,
            "notes": self.notes.copy(),
            "warnings": self.warnings.copy(),
            "diagnostics": diagnostics,
        }

    def summary(self) -> str:
        """Describe the achieved tuning score, selection and any warnings."""
        scores = str(self.scores) if self.scores.size else "unavailable"
        rule = (
            f"Thresholds {self.thresholds}"
            if self.thresholds.size
            else "Decision matrix"
        )
        lines = [
            f"{self.task.value} | {self.method} | averaging={self.average.value}",
            f"Decision rule {self.rule}",
            f"{rule} | {self.metric} scores {scores}",
        ]
        details = self.diagnostics or {}
        if methods := details.get("solver_methods"):
            if self.method == "mixed":
                lines.append("Solvers in column order: " + ", ".join(methods))
            elif self.method != methods[0]:
                lines.append(f"Binary solver: {methods[0]}")
        if "independent_score" in details:
            lines.append(
                f"Score {self.score:.6f} | independent cutoffs "
                f"{details['independent_score']:.6f}"
            )
        if details.get("optimality") == "global":
            lines.append(
                "Global optimum over class cutoffs | "
                f"{details['vectors_evaluated']:,} vectors"
            )
        elif details.get("optimality") == "approximate":
            lines.append(
                "Approximate | upper bound on improvement "
                f"{details['gap_upper_bound']:.6g}"
            )
        if "direction" in details and "tie_policy" in details:
            lines.append(f"Objective {details['direction']} | {details['tie_policy']}")
        if "inclusive" in details and self.task == Task.BINARY:
            comparison = ">=" if details["inclusive"] else ">"
            lines.append(f"Positive if score {comparison} {self.threshold!r}")
        if "k_realized" in details:
            total = f" of {details['n_obs']}" if "n_obs" in details else ""
            lines.append(f"Predicted positives {details['k_realized']}{total}")
        if "positive_weight" in details:
            lines.append(
                f"Positive weight {details['positive_weight']:g} "
                f"of {details['total_weight']:g}"
            )
        if details.get("tie_discrepancy", 0) > 1e-12:
            lines.append(
                f"Scan before enforcing ties (order-dependent) "
                f"{details['score_theoretical']:.6g} | "
                f"achieved {details['score_actual']:.6g} "
                "(equal scores must stay together)"
            )
        lines.extend(self.notes)
        lines.extend(f"Warning: {warning}" for warning in self.warnings)
        return "\n".join(lines)

    def __repr__(self) -> str:
        """Clean representation showing what matters."""
        score = f"{self.score:.3f}" if self.scores.size else "unavailable"
        match self.task:
            case Task.BINARY:
                return (
                    f"OptimizationResult(threshold={self.threshold:.3f}, "
                    f"{self.metric}={score})"
                )
            case _:
                return (
                    f"OptimizationResult(task={self.task.value}, {self.metric}={score})"
                )


def report_binary_searches(
    result: OptimizationResult, searches: list[OptimizationResult]
) -> OptimizationResult:
    """Keep one solver per independent cutoff or one for a pooled search."""
    methods = tuple(search.method for search in searches)
    kind = "class" if result.task == Task.MULTICLASS else "label"
    warnings = []
    for index, search in enumerate(searches):
        scope = (
            "shared cutoff" if result.average == Average.MICRO else f"{kind} {index}"
        )
        warnings.extend(f"{scope}: {warning}" for warning in search.warnings)

    method = result.method
    if len(set(methods)) > 1:
        method = "mixed"
    elif method not in {"independent", "micro"} or any(
        "fallback_from" in (search.diagnostics or {}) for search in searches
    ):
        method = methods[0]
    return replace(
        result,
        method=method,
        warnings=result.warnings + warnings,
        diagnostics={**(result.diagnostics or {}), "solver_methods": methods},
    )


def binary_decision(
    *,
    threshold: float,
    score: float | None,
    comparison: str,
    metric: str,
    method: str,
    diagnostics: dict[str, Any] | None = None,
    notes: list[str] | None = None,
) -> OptimizationResult:
    """Use one comparison for prediction and reporting."""
    from .validation import make_binary_predictor

    if comparison not in (">", ">="):
        raise ValueError("comparison must be '>' or '>='")
    return OptimizationResult(
        thresholds=np.array([threshold], dtype=float),
        scores=np.array([] if score is None else [score], dtype=float),
        predict=make_binary_predictor(threshold, comparison),
        task=Task.BINARY,
        average=Average.NONE,
        method=method,
        metric=metric,
        notes=notes or [],
        diagnostics={**(diagnostics or {}), "inclusive": comparison == ">="},
    )


def infer_task_with_explanation(
    y_true: ArrayLike | None, y_score: ArrayLike
) -> tuple[Task, list[str], list[str]]:
    """Infer task type with detailed explanation.

    Args:
        y_true: True labels (not currently used for inference, reserved for future)
        y_score: Predicted scores or probabilities used for task inference

    Returns:
        Inferred task type
        notes : list[str]
        Explanation of inference logic
        warnings : list[str]
        Any assumptions or caveats

    Raises:
        ValueError: If y_score shape cannot be interpreted for task inference.
    """
    y_score = np.asarray(y_score)
    notes: list[str] = []
    warnings: list[str] = []

    if y_score.ndim == 1:
        notes.append("Detected 1D scores → binary classification")
        return Task.BINARY, notes, warnings

    if y_score.ndim == 2:
        _n_samples, n_outputs = y_score.shape

        if n_outputs == 1:
            notes.append("Detected 2D scores with 1 column → binary classification")
            return Task.BINARY, notes, warnings

        if n_outputs == 2:
            # Check if probabilities sum to 1
            prob_sums = np.sum(y_score, axis=1)
            if np.allclose(prob_sums, 1.0, rtol=0.05):
                notes.append("Probabilities sum to 1 → multiclass classification")
                return Task.MULTICLASS, notes, warnings
            notes.append("Probabilities don't sum to 1 → multilabel classification")
            warnings.append("Assuming independent binary labels")
            return Task.MULTILABEL, notes, warnings

        # n_outputs > 2
        prob_sums = np.sum(y_score, axis=1)
        if np.allclose(prob_sums, 1.0, rtol=0.05):
            notes.append(
                f"Probabilities sum to 1 with {n_outputs} classes → multiclass"
            )
            return Task.MULTICLASS, notes, warnings
        notes.append(
            f"Probabilities don't sum to 1 with {n_outputs} outputs → multilabel"
        )
        warnings.append("Assuming independent binary labels")
        return Task.MULTILABEL, notes, warnings

    raise ValueError(f"Cannot infer task from shape {y_score.shape}")


def select_method_with_explanation(
    task: Task,
    metric: str,
    n_samples: int,
    *,
    average: Average = Average.AUTO,
) -> tuple[str, list[str]]:
    """Select optimization method with explanation.

    Args:
        task: Classification task type
        metric: Metric to optimize
        n_samples: Number of samples (may influence method selection)
        average: Requested empirical averaging strategy.

    Returns:
        Selected method name
        notes : list[str]
        Explanation of method selection

    Raises:
        ValueError: If task type is unknown or not supported.
    """
    notes = []

    match task:
        case Task.BINARY:
            # sort_scan is exact for any metric that is piecewise-constant in the
            # threshold and has a vectorized implementation. Consult the registry
            # rather than a hardcoded list so custom metrics benefit too.
            from .metrics_core import has_vectorized_implementation, is_piecewise_metric

            if is_piecewise_metric(metric) and has_vectorized_implementation(metric):
                notes.append(f"Using O(n log n) exact optimization for {metric}")
                return "sort_scan", notes
            notes.append(f"Using scipy optimization for {metric}")
            return "minimize", notes

        case Task.MULTICLASS:
            if average == Average.MICRO:
                return "micro", ["Using a shared cutoff for micro averaging"]
            if metric == "f1":
                notes.append("Using coordinate ascent for coupled multiclass F1")
                return "coord_ascent", notes
            notes.append(f"Using independent per-class optimization for {metric}")
            return "independent", notes

        case Task.MULTILABEL:
            if average == Average.MICRO:
                return "coordinate_ascent", ["Optimizing pooled counts across labels"]
            notes.append(f"Using independent per-label optimization for {metric}")
            return "independent", notes

        case _:
            raise ValueError(f"Unknown task: {task}")


def select_average_with_explanation(
    task: Task, metric: str
) -> tuple[Average, list[str]]:
    """Select averaging strategy with explanation.

    Args:
        task: Classification task type
        metric: Metric to optimize

    Returns:
        Selected averaging strategy
        notes : list[str]
        Explanation of averaging selection

    Raises:
        ValueError: If task type is unknown or not supported.
    """
    notes = []

    match task:
        case Task.BINARY:
            notes.append("Binary classification → no averaging needed")
            return Average.NONE, notes

        case Task.MULTICLASS | Task.MULTILABEL:
            if metric in ["f1", "precision", "recall"]:
                notes.append(
                    f"Using macro averaging for {metric} (balanced across classes)"
                )
                return Average.MACRO, notes
            notes.append(f"Using macro averaging for {metric}")
            return Average.MACRO, notes

        case _:
            raise ValueError(f"Unknown task: {task}")
