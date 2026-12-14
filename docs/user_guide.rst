How to choose a decision rule
=============================

The package starts with scores from a trained classifier. It does not train
the classifier. Choose a rule according to the information you can supply.

* **Labels and scores** — use ``optimize_thresholds(y, p)``. The default
  empirical mode measures F1 against the supplied labels. Try
  ``metric="precision"``, ``"recall"`` or ``"accuracy"`` for other objectives.
* **Calibrated probabilities** — use
  ``optimize_thresholds(None, p, mode="expected")`` for F-beta from
  expected counts. For example, ten observations scored at 0.2 contribute
  two expected positives. Calibration means about two in ten such cases
  really are positive.
* **Known payoffs** — use ``mode="bayes"`` with a binary utility mapping
  or class-specific false positive and false negative costs. A binary
  utility mapping takes precedence even when mode defaults to empirical.
* **A cost for each outcome and action** — use
  ``optimize_decisions(p, cost_matrix)``. This chooses the action with
  the lowest probability-weighted cost. See :doc:`advanced`.

Tasks and averages
------------------

Use a vector of positive-class scores for binary classification. For a
matrix, columns represent classes or labels. Use ``task="multiclass"``
for mutually exclusive true classes and ``task="multilabel"`` when several
labels can apply. For one predicted winner, use expected multiclass F1
with calibrated probabilities or empirical F1 with ``method="coord_ascent"``
and strict comparison. Empirical independent fits return a binary matrix
and can select multiple classes, even with multiclass training labels.
Specify the task if row sums could make automatic detection ambiguous.

Macro averaging gives each class equal weight. Weighted averaging uses
class support. Micro averaging pools counts before calculating the score.
A row weight changes that observation's contribution to counts, independently
of which average you choose.

.. code-block:: python

   import numpy as np
   from optimal_cutoffs import optimize_thresholds

   p = np.array([0.1, 0.4, 0.6, 0.9])
   fit = optimize_thresholds(None, p, mode="expected",
                             sample_weight=np.array([1, 1, 1, 10]))
   print(fit.predict(p))          # [0 0 1 1]
   print(round(fit.score, 6))     # 0.909953

This rule assigns 11 units of weight to positives. Their expected true
positive count is 9.6 and total expected positives are 10.1. F1 is
``2 * 9.6 / (11 + 10.1)``. See :doc:`joint_cutoffs` for competition between classes.

What the result records
-----------------------

Use ``fit.predict(new_scores)`` so comparison, tie handling and class order
stay consistent. For a binary cutoff inspect ``fit.threshold``. For several
cutoffs inspect ``fit.thresholds``. A decision matrix has no cutoffs.

``fit.score`` summarizes the objective. ``fit.scores`` contains the
component scores when available. Check ``fit.metric``, ``fit.method``,
``fit.notes`` and ``fit.warnings`` before interpreting the number.
``fit.diagnostics`` varies by method. For a policy created without data
the exported score is null. The exported dictionary cannot predict.

How a call moves through the package
------------------------------------

#. ``api.py`` checks the request and routes it by mode and task.
   ``core.py`` defines the task and averaging choices and the common result.
#. Empirical calls use ``binary.py``, ``multiclass.py`` or ``multilabel.py``.
   ``piecewise.py`` handles sorted binary splits. ``expected.py`` computes
   expected counts and delegates joint multiclass search to ``joint.py``.
   ``bayes_core.py`` handles utilities and costs.
#. ``validation.py`` contains shared comparison and class selection rules.
   The selected method returns an ``OptimizationResult`` with its prediction
   function attached.

The public namespaces are :doc:`metrics <api/metrics>` for scoring and
registration, :doc:`cv <api/cv>` for evaluating cutoffs, ``bayes`` for
cost policies and ``algorithms`` for direct access to individual solvers.
Start with the two top-level functions in :doc:`quickstart`.
