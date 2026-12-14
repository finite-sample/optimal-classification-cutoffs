"""Small exhaustive study. Run with python benchmarks/joint_cutoffs.py.

The three-row failure was known before this design. For each fixed seed, draw
3 or 5 rows, 3 or 4 classes, uniform or skewed mean shares and concentration
1 or 10. Measure the loss relative to the best threshold vector and the best
unrestricted assignment. Separately integrate realized F1 over independent
categorical draws. A missing class with no predictions contributes zero.
"""

import logging
from itertools import product

import numpy as np

from optimal_cutoffs import optimize_thresholds


def evaluate(p):
    """Score every assignment under both objectives without package scoring code."""
    n, k = p.shape
    labels = np.array(list(product(range(k), repeat=n)))
    chosen = labels[:, :, None] == np.arange(k)
    counts = chosen.sum(1)
    ratio = (2 * (chosen * p).sum(1) / (counts + p.sum(0))).mean(1)
    realized = np.zeros(len(labels))
    # Linearity across classes allows summing 2**n outcomes per class.
    outcomes = np.array(list(product([0, 1], repeat=n)))
    for j in range(k):
        mass = np.where(outcomes, p[:, j], 1 - p[:, j]).prod(1)
        tp = chosen[:, :, j] @ outcomes.T
        denominator = counts[:, j, None] + outcomes.sum(1)
        realized += (2 * tp / np.maximum(1, denominator)) @ mass / k

    def index(predictions):
        return np.ravel_multi_index(tuple(predictions), (k,) * n)

    def decide(t):
        return [
            max([j for j in range(k) if row[j] > t[j]] or range(k), key=row.__getitem__)
            for row in p
        ]

    grid = product(*(np.unique(np.r_[0, column]) for column in p.T))
    feasible = sorted({index(decide(t)) for t in grid})
    best = ratio[feasible].max()
    expected_best = realized[feasible].max()
    output = {}
    for method in ("independent", "coord_ascent", "auto"):
        fit = optimize_thresholds(
            None, p, mode="expected", task="multiclass", average="macro", method=method
        )
        idx = index(fit.predict(p))
        np.testing.assert_allclose(fit.score, ratio[idx], atol=1e-12)
        output[method] = best - ratio[idx]
        if method == "auto":
            output["objective"] = expected_best - realized[idx]
    output["restriction"] = ratio.max() - best
    return output


def main(seeds):
    """Report paired differences on the same probability matrices."""
    logger = logging.getLogger(__name__)
    records = []
    for n, k, skew, concentration, seed in product(
        (3, 5), (3, 4), (False, True), (1, 10), seeds
    ):
        prior = np.geomspace(1, 0.1, k) if skew else np.ones(k)
        rng = np.random.default_rng([20261213, n, k, int(skew), concentration, seed])
        p = rng.dirichlet(concentration * prior / prior.sum(), size=n)
        records.append(evaluate(p))
    logging.basicConfig(level=logging.INFO)
    logger.info("cases %d", len(records))
    for metric in records[0]:
        gap = np.array([row[metric] for row in records])
        logger.info(
            "%s misses %d mean %.6f max %.6f",
            metric,
            sum(gap > 1e-10),
            gap.mean(),
            gap.max(),
        )


if __name__ == "__main__":
    main(range(10))
    main(range(10, 20))
