"""Compare search budgets with python benchmarks/joint_search.py."""

import logging
import tracemalloc
from time import perf_counter

import numpy as np

from optimal_cutoffs import optimize_thresholds
from optimal_cutoffs.joint import _Problem


def probabilities(n, k, regime, seed):
    """Quantize skewed draws to tenths in the ties regime."""
    rng = np.random.default_rng(seed)
    alpha = np.ones(k) if regime == "even" else np.geomspace(1, 0.1, k)
    p = rng.dirichlet(5 * alpha / alpha.sum(), n)
    return rng.multinomial(10, p) / 10 if regime == "ties" else p


def score(p, cuts):
    """Recompute the strict decision rule and expected counts independently."""
    eligible = p > cuts
    winners = np.where(eligible, p, -np.inf).argmax(1)
    labels = np.where(eligible.any(1), winners, p.argmax(1))
    selected = np.eye(p.shape[1])[labels]
    denominator = p.sum(0) + selected.sum(0)
    return np.mean(2 * (selected * p).sum(0) / np.where(denominator, denominator, 1))


def fit(p, method):
    """Include both default starts in the experimental six-start budget."""
    result = optimize_thresholds(
        None,
        p,
        task="multiclass",
        average="macro",
        mode="expected",
        method="coord_ascent" if method == "six" else method,
    )
    cuts, value = result.thresholds, result.score
    if method == "six":
        k = p.shape[1]
        rows, counts = np.unique(p, axis=0, return_counts=True)
        problem = _Problem(rows, counts.astype(float), 1.0, ">", np.ones(k) / k)
        grid = [np.unique(np.r_[col, 0.0]) for col in rows.T]
        for start in np.quantile(p, [0.25, 0.5, 0.75, 0.9], axis=0):
            candidate, _, _ = problem.ascend(grid, start)
            trial = problem.score(candidate)
            if trial > value + 1e-12:
                cuts, value = candidate, trial
    return cuts, value


def compare(method):
    """Measure time without allocation tracing, then trace one large fit separately."""
    runs = []
    for n, k in [(300, 5), (2000, 8), (10000, 5)]:
        for regime in ("even", "skew", "ties"):
            for seed in range(41, 46):
                p = probabilities(n, k, regime, seed)
                fresh = probabilities(5000, k, regime, seed + 1000)
                start = perf_counter()
                cuts, reported = fit(p, method)
                ms = 1000 * (perf_counter() - start)
                actual = score(p, cuts)
                np.testing.assert_allclose(actual, reported, rtol=0, atol=1e-10)
                runs.append((actual, score(fresh, cuts), ms))
    p = probabilities(10000, 5, "skew", 41)
    tracemalloc.start()
    fit(p, method)
    peak = tracemalloc.get_traced_memory()[1] / 2**20
    tracemalloc.stop()
    logging.getLogger(__name__).info(
        "%s fit %.6f fresh %.6f mean %.1f ms peak %.3f MiB",
        method,
        *np.mean(runs, axis=0),
        peak,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    for budget in ("independent", "coord_ascent", "six"):
        compare(budget)
