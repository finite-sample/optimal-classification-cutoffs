Multiclass decisions
====================

Keep probability columns in the same order when fitting and predicting.
The meaning of a cutoff depends on the objective.

* Empirical margin search chooses the largest difference between a class
  probability and its cutoff. Independent scans fit separate binary
  problems and then select the highest qualifying probability. Both
  return one class per row. Use ``result.rule`` to identify the decision
  and ``result.method`` to identify the search.
* Expected macro and weighted F-beta use the highest probability among
  qualifying classes. The highest probability overall wins if none qualify.
  See :doc:`../joint_cutoffs` for ties, bounds and the exact search limit.
* With a general cost matrix the winner is an action. There may be more
  actions than classes. See :doc:`../advanced`.

Use the fitted predictor to preserve the actual decision rule. For several
simultaneous labels, choose ``task="multilabel"`` instead.
