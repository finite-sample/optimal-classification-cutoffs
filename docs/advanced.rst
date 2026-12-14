Costs, calibration and deployment
=================================

Binary error costs
------------------

With zero cost for correct decisions, a positive prediction costs
``(1 - p) * cost_fp`` in expectation and a negative prediction costs
``p * cost_fn``. Equating them gives ``cost_fp / (cost_fp + cost_fn)``.

.. code-block:: python

   import numpy as np
   from optimal_cutoffs import bayes, optimize_thresholds

   print(bayes.threshold(cost_fp=1, cost_fn=3))  # 0.25
   p = np.array([0.10, 0.25, 0.60])
   fit = optimize_thresholds(None, p, mode="bayes", comparison=">=",
                             utility={"tp": 0, "tn": 0, "fp": -1, "fn": -3})
   print(fit.predict(p))  # [0 1 1]

Payoffs use negative numbers for losses. At 0.25 both actions have equal
expected cost. The chosen comparison determines which action wins that tie.

When manual review is an option
--------------------------------

Suppose review costs 0.70 regardless of the true class. For the first row,
review costs less than either automatic action. For the second, predicting
positive costs only 0.40.

.. code-block:: python

   import numpy as np
   from optimal_cutoffs import optimize_decisions

   p = np.array([[0.8, 0.2], [0.4, 0.6]])
   costs = np.array([[0, 1, 0.7], [5, 0, 0.7]])
   fit = optimize_decisions(p, costs)
   print(fit.predict(p))         # [2 1]
   print(round(fit.score, 2))    # 0.55

The two rows of the matrix correspond to true classes. Columns are the
three actions. A tie goes to the first minimum. To create a rule before
any scores arrive, use ``bayes.policy(costs)`` from ``optimal_cutoffs.bayes``.

Evaluation and deployment
-------------------------

Train the classifier on training data. For expected scores or costs,
check calibration on data the classifier did not train on. Select cutoffs
on validation data and reserve a final test set to evaluate the whole rule.
See :doc:`api/cv` for assessing how much the cutoff varies across splits.

Record class order, action names, comparison, objective, model version
and the result dictionary. Keep the cost matrix for matrix policies.
When deploying, check that predictions match the fitted rule on examples
with ties, no qualifying classes and more than one qualifying class.
Recheck calibration and realized costs when the population changes.
