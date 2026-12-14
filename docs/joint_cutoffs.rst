Joint multiclass cutoffs
========================

Use this when each observation must receive exactly one class, you have
calibrated class probabilities and you care about macro F1. A cutoff that
works well for one class can prevent another class from winning any rows.

.. code-block:: python

    import numpy as np
    from optimal_cutoffs import optimize_thresholds

    p = np.array([[0.80, 0.10, 0.10],
                  [0.45, 0.40, 0.15],
                  [0.10, 0.10, 0.80]])
    result = optimize_thresholds(None, p, mode="expected")
    print(result.predict(p))                 # [0 1 2]
    print(round(result.score, 6))            # 0.653780
    print(result.diagnostics["optimality"])  # global
    print(result.summary())

Each class qualifies when its probability exceeds its cutoff. Pass
``comparison=">="`` to include equality. The highest probability among
qualifiers wins. If none qualifies, the highest probability overall wins.
The first column wins a tie. Keep the same column order when predicting.

With ``method="independent"``, classes 0 and 1 both qualify on the middle
row. Class 0 wins and the predictions are 0, 0, 2. Macro F1 is 0.508919.
Raising the first cutoff to 0.45 under the strict rule lets class 1 win.
Several vectors can give the same decisions on the rows used for tuning.
They may disagree on future rows.

What the score means
--------------------

For class k, let T be the sum of its probabilities on rows assigned to k,
P the number of rows assigned to k, and A the sum of its probabilities
across all rows. All three sums use sample weights when supplied.
The class score is ``(1 + beta²) T / (P + beta² A)``, with zero for an
empty denominator. Macro averaging gives all classes equal influence.
With ``average="weighted"``, class weights come from observed frequencies
when labels are supplied and expected frequencies otherwise.

This objective computes F-beta from expected counts. Averaging the F-beta
scores of possible realized label sets is a different objective. The reported
optimum applies to the supplied rows, class order, comparison and threshold
rule. It says nothing about the best unrestricted assignment or performance
on future data. Evaluate the fitted rule on separate labeled observations.

Choosing a search
-----------------

* **auto** (default) enumerates small grids and uses coordinate ascent
  for larger ones. This applies to expected multiclass macro and weighted
  F-beta. Binary, multilabel, empirical and micro averaging use separate paths.
* **exact** checks every distinct cutoff pattern in [0, 1]. For a strict
  comparison each column needs its observed values and zero. For an inclusive
  comparison it needs its observed values and one. Between adjacent values
  eligibility cannot change. Rows with zero weight do not affect this grid.
  Distinct vectors can yield identical predictions.
* **coord_ascent** starts from the independent cutoffs and again from all
  ones. Each update scans all boundaries for one class, holding the others
  fixed. A pass stops the search if no update improves the score by more
  than 1e-12. Each start has a limit of 20 passes. The better result wins.
* **independent** retains the earlier one-vs-rest rule. An explicit
  ``method="sort_scan"`` also selects these independent scans.

Enumeration cost grows as the product of the column grid sizes. Multiply
that product by the number of distinct positive-weight probability rows
and the number of classes to estimate the work. Identical rows always
receive the same prediction, so joint search adds their weights together.
Expanding frequency weights into repeated rows leaves this budget unchanged.
Auto enumerates up to 2 million such entries. An explicit exact
request above 50 million raises an error. Enumeration runs in batches.

What extra computation buys
----------------------------

For large inputs, keep ``auto`` unless fitting time is critical. Run
``python benchmarks/joint_search.py`` to compare 45 simulations across
three sizes (300 rows and 5 classes, 2,000 and 8, 10,000 and 5), three
probability patterns (balanced, skewed and skewed in tenths) and five seeds.
Each fit is scored again on 5,000 fresh rows from the same distribution.

================  ==========  ==========  =============
Search            Fit F1      Fresh F1    Mean time
================  ==========  ==========  =============
Independent       0.431396    0.432032    3.7 ms
Two starts        0.456108    0.455400    43.5 ms
Six starts        0.456125    0.455340    130.0 ms
================  ==========  ==========  =============

The experimental search adds four starts at column quantiles of 25, 50,
75 and 90 percent. It barely improved the fit and showed no average gain
on fresh rows, so it is only in the benchmark. Both scores are macro F1
from expected counts. Real labels and miscalibration could change the
ranking. Times are illustrative. In a separate 10,000-row skewed run,
peak allocations traced during fitting were 1.85 MiB for independent
search and 1.94 MiB for either joint search. These exclude the input
and do not measure total process memory.

Reading the diagnostics
-----------------------

``result.diagnostics`` records the comparison, independent score, stop
reason, optimality, upper bound and gap upper bound. An exact search also
records the number of vectors evaluated. Coordinate ascent records the
number of starts and passes of the winning run.

For an approximate solution the upper bound averages the best separate
binary scores. Each class could select its own best rows if the classes
did not compete. With nonnegative weights, the best binary F-beta decision
takes a prefix in descending probability order, since adding a row helps
exactly when its probability exceeds the current score divided by
``1 + beta²``. Allowing such overlapping choices can only raise the
best possible score. The gap is therefore a ceiling on the improvement
left, possibly a loose one. It is neither an estimated loss nor a
confidence interval.
