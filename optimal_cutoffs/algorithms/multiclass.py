"""Multiclass classification algorithms.

Specific algorithms moved from the top-level API.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from ..core import OptimizationResult


def ovr_independent(
    y_true: ArrayLike,
    y_score: ArrayLike,
    *,
    metric: str = "f1",
    method: str = "auto",
    sample_weight: ArrayLike | None = None,
    average: str = "macro",
    comparison: str = ">",
    tolerance: float = 1e-10,
) -> OptimizationResult:
    """Independent per-class optimization (One-vs-Rest).

    Predicts one winner per row after fitting the cutoffs independently.
    Moved from optimize_ovr_independent().
    """
    from ..api import _independent_method, optimize_thresholds

    if average not in ("macro", "weighted"):
        raise ValueError("Use macro or weighted averaging for per-class cutoffs")
    return optimize_thresholds(
        y_true,
        y_score,
        task="multiclass",
        metric=metric,
        method=_independent_method(method),
        sample_weight=sample_weight,
        comparison=comparison,
        tolerance=tolerance,
        average=average,
    )


def ovr_margin(
    y_true: ArrayLike,
    y_score: ArrayLike,
    *,
    metric: str = "f1",
    max_iter: int = 30,
    sample_weight: ArrayLike | None = None,
    average: str = "macro",
    comparison: str = ">",
    tolerance: float = 1e-10,
) -> OptimizationResult:
    """Margin-based prediction with coordinate ascent.

    Ensures exactly one class predicted per sample (single-label).
    Uses argmax(p_j - τ_j) decision rule.
    Moved from optimize_ovr_margin().
    """
    from ..api import optimize_thresholds

    if average not in ("macro", "weighted"):
        raise ValueError("Use macro or weighted averaging for per-class cutoffs")
    return optimize_thresholds(
        y_true,
        y_score,
        task="multiclass",
        metric=metric,
        method="coord_ascent",
        sample_weight=sample_weight,
        comparison=comparison,
        tolerance=tolerance,
        average=average,
        max_iter=max_iter,
    )


coordinate_ascent = ovr_margin
