Cross-Validation Utilities
==========================

The cv module provides functions for robust threshold estimation using cross-validation techniques.

Cross-Validation Functions
--------------------------

.. autofunction:: optimal_cutoffs.cv.cross_validate

.. autofunction:: optimal_cutoffs.cv.nested_cross_validate

Evaluating a cutoff
-------------------

Use validation scores produced without training on those rows. Each split
chooses a cutoff on one part and evaluates it on the remaining rows.
The classifier itself is never refitted by this function.

.. code-block:: python

   import numpy as np
   from optimal_cutoffs import cv

   y = np.array([0, 1, 1, 0, 1, 0, 0, 1])
   p = np.array([0.1, 0.4, 0.8, 0.3, 0.7, 0.5, 0.2, 0.9])
   cuts, scores = cv.cross_validate(y, p, cv=2, random_state=42)
   print(cuts, scores)

Each held-out score compares the fitted predictions with actual labels,
even if the training objective uses expected counts.

Each split returns one score. For multiclass F1, a fit with no averaging
specified in its result (including Bayes decisions) uses macro averaging
for validation. For multiclass accuracy, count correct rows. Macro F1 averages over every
class, counting an absent class with no predictions as zero. For multilabel
data the decisions are binary columns. Micro averaging pools counts.

Should you tune at all?
-----------------------

Use ``cross_validate`` to evaluate a specified tuning procedure. Use
``nested_cross_validate`` to evaluate the choice between tuning and a
fixed baseline. Supply out-of-sample scores in both cases. Neither function
refits the underlying classifier.

.. code-block:: python

   import numpy as np
   from optimal_cutoffs import cv

   rng = np.random.default_rng(0)
   p = rng.random(90)
   y = rng.binomial(1, p)
   w = rng.uniform(0.1, 2, len(y))
   cuts, scores = cv.nested_cross_validate(
       y, p, inner_cv=3, outer_cv=5, random_state=4, sample_weight=w
   )
   print(cuts.round(3))    # [0.41  0.5   0.473 0.5   0.41 ]
   print(scores.round(3))  # [0.557 0.422 0.639 0.78  0.799]

Each outer split holds back the rows used to report performance. Inside
its training portion, fit the requested procedure on each inner training
split and compare both rules on the inner validation rows. Average those
scores equally across folds. Observation weights apply within each fold.
The fixed rule wins ties.

The baseline uses 0.5 for binary and multilabel decisions. For multiclass
it chooses the largest probability, represented by zero cutoffs. When
tuning wins, the reported cutoffs come from fitting the entire outer
training portion. The returned arrays contain the selected cutoffs and
held-out score for each outer split. Fold scores measure the selection
procedure. They do not identify a single deployment cutoff.

Small classes may be missing from some folds. Use fewer folds when the
minority class has too few examples to support stratification. Training
sets overlap, so treating the fold scores as independent observations can
understate uncertainty.
