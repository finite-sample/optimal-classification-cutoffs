"""Multilabel classification algorithms.

Specific algorithms moved from the top-level API.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from ..core import OptimizationResult


def macro_independent(
    y_true: ArrayLike,
    y_score: ArrayLike,
    *,
    metric: str = "f1",
    method: str = "auto",
    sample_weight: ArrayLike | None = None,
    comparison: str = ">",
    tolerance: float = 1e-10,
) -> OptimizationResult:
    """Independent per-label optimization (macro averaging).

    Each label optimized separately as binary problem.
    Moved from optimize_macro_multilabel().
    """
    from ..api import _independent_method, optimize_thresholds

    return optimize_thresholds(
        y_true,
        y_score,
        task="multilabel",
        metric=metric,
        method=_independent_method(method),
        sample_weight=sample_weight,
        comparison=comparison,
        tolerance=tolerance,
        average="macro",
    )


def micro_coordinate_ascent(
    y_true: ArrayLike,
    y_score: ArrayLike,
    *,
    metric: str = "f1",
    max_iter: int = 30,
    sample_weight: ArrayLike | None = None,
    comparison: str = ">",
    tolerance: float = 1e-10,
) -> OptimizationResult:
    """Coordinate ascent for coupled multilabel optimization (micro averaging).

    Thresholds coupled through global TP/FP/FN counts.
    Moved from optimize_micro_multilabel().
    """
    from ..api import optimize_thresholds

    return optimize_thresholds(
        y_true,
        y_score,
        task="multilabel",
        metric=metric,
        method="coordinate_ascent",
        sample_weight=sample_weight,
        comparison=comparison,
        tolerance=tolerance,
        average="micro",
        max_iter=max_iter,
    )
