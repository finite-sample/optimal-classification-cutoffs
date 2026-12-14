"""Joint class cutoffs for F-beta computed from expected counts."""

from dataclasses import dataclass
from itertools import batched, product
from math import prod
from typing import Any

import numpy as np

from .metrics_core import fbeta_from_counts
from .validation import apply_threshold, apply_thresholds_multiclass, choose_class

# Work units are probability entries examined. Keep the default bounded even
# when a small number of distinct values masks a very large number of rows.
_AUTO_WORK = 2_000_000
_EXACT_WORK = 50_000_000
_BATCH_ENTRIES = 250_000
_MAX_PASSES = 20


@dataclass
class _Problem:
    p: np.ndarray
    w: np.ndarray
    beta: float
    comparison: str
    importance: np.ndarray

    def score(self, cuts: np.ndarray) -> float:
        """Evaluate the deployed classifier on all positive-weight rows."""
        labels = apply_thresholds_multiclass(self.p, cuts, self.comparison)
        return float(self.scores(labels))

    def scores(self, labels: np.ndarray) -> np.ndarray:
        """Evaluate one assignment or a batch of assignments."""
        chosen = labels[..., None] == np.arange(self.p.shape[1])
        tp = (chosen * (self.w[:, None] * self.p)).sum(axis=-2)
        predicted = (chosen * self.w[:, None]).sum(axis=-2)
        return (
            fbeta_from_counts(tp, predicted, self.w @ self.p, self.beta)
            @ self.importance
        )

    def exhaustive(self, grid: list[np.ndarray], initial: np.ndarray) -> np.ndarray:
        """Enumerate distinct score boundaries in bounded memory."""
        # Class-specific score boundaries are irregular. A uniform grid such
        # as scipy.optimize.brute can skip entire decision patterns.
        best, score = initial, self.score(initial)
        for batch in batched(
            product(*grid), max(1, _BATCH_ENTRIES // self.p.size), strict=False
        ):
            cuts = np.asarray(batch)
            valid = apply_threshold(self.p, cuts[:, None, :], self.comparison)
            values = self.scores(choose_class(self.p, valid))
            i = int(values.argmax())
            if values[i] > score:
                best, score = cuts[i].copy(), float(values[i])
        return best

    def coordinate(self, cuts: np.ndarray, j: int, grid: np.ndarray) -> float:
        """Find the best attainable cutoff of one class given the others."""
        # With the other cutoffs fixed each row has at most two winners.
        # Raising j's cutoff transfers switchable rows to their fixed alternatives.
        valid = apply_threshold(self.p, cuts, self.comparison)
        valid[:, j] = 0
        other = choose_class(self.p, valid)
        valid[:, j] = 1
        first = choose_class(self.p, valid)
        moving = np.flatnonzero(first != other)
        if not moving.size:
            return float(cuts[j])
        idx = moving[np.argsort(self.p[moving, j], kind="stable")]
        dest = other[idx]
        actual = self.w @ self.p
        fixed = first == j
        fixed[idx] = False

        def contribution(c, rows, mass, hits):
            positive = mass + np.r_[0, np.cumsum(self.w[rows])]
            tp = hits + np.r_[0, np.cumsum(self.w[rows] * self.p[rows, c])]
            return self.importance[c] * fbeta_from_counts(
                tp, positive, actual[c], self.beta
            )

        # Accumulate retained mass from the right to avoid subtracting nearly
        # equal totals. Each destination gains mass in the opposite direction.
        values = contribution(
            j, idx[::-1], self.w[fixed].sum(), self.w[fixed] @ self.p[fixed, j]
        )[::-1]
        delta = np.zeros(len(idx))
        for c in np.unique(dest):
            base = first == c
            incoming = dest == c
            delta[incoming] = np.diff(
                contribution(
                    c, idx[incoming], self.w[base].sum(), self.w[base] @ self.p[base, c]
                )
            )
        values[1:] += np.cumsum(delta)
        # Only evaluate cuts between complete tie groups.
        side = "right" if self.comparison == ">" else "left"
        excluded = np.searchsorted(self.p[idx, j], grid, side=side)
        return float(grid[values[excluded].argmax()])

    def ascend(
        self, grid: list[np.ndarray], initial: np.ndarray
    ) -> tuple[np.ndarray, int, bool]:
        """Stop when a full pass finds no improvement or the pass limit binds."""
        cuts, score = initial.copy(), self.score(initial)
        for iteration in range(1, _MAX_PASSES + 1):
            improved = False
            for j, choices in enumerate(grid):
                trial = cuts.copy()
                trial[j] = self.coordinate(cuts, j, choices)
                # Accept only improvements verified with the deployed decision rule.
                value = self.score(trial)
                if value > score + 1e-12:
                    cuts, score, improved = trial, value, True
            if not improved:
                return cuts, iteration, True
        return cuts, _MAX_PASSES, False


def joint_thresholds(
    p: np.ndarray,
    w: np.ndarray,
    beta: float,
    comparison: str,
    importance: np.ndarray,
    initial: np.ndarray,
    independent_scores: np.ndarray,
    method: str,
) -> tuple[np.ndarray, str, dict[str, Any]]:
    """Search all threshold policies or improve the one-vs-rest starting point.

    Args:
        p: Class probabilities with one row per observation.
        w: Nonnegative row weights.
        beta: Relative recall emphasis.
        comparison: Positive decision rule.
        importance: Class weights summing to one.
        initial: Independent cutoffs.
        independent_scores: Optimal one-vs-rest F-beta scores.
        method: Requested search strategy.

    Returns:
        Selected thresholds, actual strategy and optimization diagnostics.

    Raises:
        ValueError: If the search is unknown or exact enumeration is too large.
    """
    active = w > 0
    p, w = p[active], w[active]
    if method != "independent":
        # Identical rows always choose the same class. Frequency expansion
        # must not change the search budget or trigger the exact-work guard.
        p, groups = np.unique(p, axis=0, return_inverse=True)
        w = np.bincount(groups.ravel(), weights=w)
    problem = _Problem(p, w, beta, comparison, importance)
    endpoint = 0.0 if comparison == ">" else 1.0
    grid = [np.unique(np.r_[col, endpoint]) for col in problem.p.T]
    work = prod(map(len, grid)) * problem.p.size
    if method == "auto":
        method = "exact" if work <= _AUTO_WORK else "coord_ascent"
    initial_score = problem.score(initial)
    info: dict[str, Any] = {
        "independent_score": initial_score,
        "comparison": comparison,
    }
    if method == "exact":
        if work > _EXACT_WORK:
            raise ValueError("The exact search is too large. Use method='auto'.")
        cuts = problem.exhaustive(grid, initial)
        info["vectors_evaluated"] = prod(map(len, grid))
        info["stop_reason"] = "exhausted"
    elif method == "coord_ascent":
        # Starting with no eligible classes exercises the argmax fallback.
        # The same labels can have different neighbors under different cutoffs.
        starts = [initial, np.ones_like(initial)]
        searches = [problem.ascend(grid, start) for start in starts]
        cuts, passes, done = max(searches, key=lambda run: problem.score(run[0]))
        info["starts"] = len(starts)
        info["passes"] = passes
        info["stop_reason"] = "no_improvement" if done else "pass_limit"
    elif method == "independent":
        cuts = initial
        info["stop_reason"] = "independent"
    else:
        raise ValueError(
            "Choose auto, exact, coord_ascent or independent for class cutoffs"
        )
    # Dropping the single-class constraint can only increase the optimum.
    info["optimality"] = "global" if method == "exact" else "approximate"
    info["upper_bound"] = float(importance @ independent_scores)
    return cuts, method, info
