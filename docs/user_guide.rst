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
labels can apply. Multiclass prediction returns one class index per row.
Multilabel prediction returns a binary matrix, even when each row of the
training labels happens to contain just one positive.
Specify the task if row sums could make automatic detection ambiguous.
For empirical multiclass fitting and cross-validation, pass class indices
or one indicator column per class with exactly one positive in each row.
Cross-validation determines the task once before splitting the data.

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

Search and prediction
---------------------

``fit.method`` tells you how the package chose the cutoffs. ``fit.rule``
tells you how those cutoffs turn new scores into decisions. For example,
coordinate ascent adjusts one cutoff at a time. For empirical multiclass macro F1,
coordinate ascent uses the largest margin. For expected multiclass macro
F1, it uses the highest qualifying probability. These rules can disagree.

Suppose probabilities are 0.55, 0.35 and 0.10 and cutoffs are 0.45, 0
and 0. The first class has the highest eligible probability, but the
second class has the largest margin (0.35 versus 0.10).

* ``binary_threshold`` and ``per_label`` compare scores with their cutoffs.
* ``highest_eligible`` selects the largest qualifying probability, falling
  back to the largest overall. Empirical independent scans use this rule too.
* ``largest_margin`` maximizes probability minus cutoff.
* ``minimum_expected_cost`` selects the least costly action given all
  probabilities and the action costs.

Choosing a comparison
~~~~~~~~~~~~~~~~~~~~~

For empirical multiclass macro or weighted F1, the default rule ranks
classes by their margins. A class can win even when all margins are
negative. There is no eligibility test at zero, so ``comparison=">="``
with this rule raises an error.

Earlier versions silently switched to independent cutoffs for that call.
To reproduce the earlier predictions, choose ``method="independent"``
explicitly. To use the largest margin, omit the comparison argument.

.. code-block:: python

   import numpy as np
   from optimal_cutoffs import optimize_thresholds

   y = np.array([0, 1, 2])
   p = np.array([[0.8, 0.1, 0.1], [0.45, 0.4, 0.15], [0.1, 0.1, 0.8]])
   new = np.array([[0.58, 0.23, 0.19]])
   margin = optimize_thresholds(y, p)
   print(margin.rule, margin.predict(new))  # largest_margin [1]
   for op in (">", ">="):
       fit = optimize_thresholds(y, p, method="independent", comparison=op)
       print(fit.rule, fit.predict(new))  # highest_eligible [0] for both

The largest margin is 0.23 for class 1, ahead of 0.58 − 0.375 = 0.205
for class 0. With the independent cutoffs, no class qualifies, so class 0
wins on probability. No score equals its cutoff in either fit.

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

For independent empirical fits, ``fit.diagnostics["solver_methods"]`` gives
the solver for each probability column in order. A shared multiclass
micro cutoff has one entry, even though the fitted rule repeats that
cutoff across classes. The fitted sequence is a tuple. The exported
report uses a list.

For example, if SciPy fails for class 0 and succeeds for classes 1 and 2,
``fit.method`` is ``"mixed"`` and the solver sequence is
``("sort_scan", "minimize", "minimize")``. If all three attempts fail,
``fit.method`` is ``"sort_scan"``. Warnings identify the affected class or
label by its zero-based column index. Check ``fit.rule`` separately to
see how predictions are made.

The fitted fields, cutoff values, scores and diagnostic entries are
read-only. Previously, changing a cutoff in place could change predictions
without updating the reported score. Use ``fit.thresholds.copy()`` for a
writable array or ``fit.to_dict()`` for an editable report. Editing either
leaves the fitted rule unchanged. You can still append text to ``fit.notes``
and ``fit.warnings``.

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

How fitting options work
------------------------

A named algorithm fixes the task or rule and sends the remaining options
through the same validation as ``optimize_thresholds``. For example,
``algorithms.ovr_independent`` fixes independent multiclass cutoffs.
Its ``method`` chooses the binary classification optimizer used for each class.
Cross-validation fits on the training rows and scores the predictions on
the held-out rows.

* For binary scores, omit ``average``. For scores outside [0, 1], use
  ``require_proba=False`` with ``method="sort_scan"``.
* A multiclass micro fit shares one cutoff. Multilabel micro fitting tunes
  several cutoffs against pooled counts.
* For expected F1, omit ``tolerance``. For a cost or utility rule, omit
  search settings and averaging. In cross-validation, ``metric`` still
  determines how to evaluate that rule.
