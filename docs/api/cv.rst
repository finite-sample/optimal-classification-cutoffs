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
even if the training objective uses expected counts. The function named
``nested_cross_validate`` currently performs only the outer splits. Do
not use it to estimate the effect of a separate inner model search.

The training portions can overlap across folds. Their cutoffs are dependent,
so a standard error that assumes independent draws can mislead. Refit on
all validation rows after choosing the procedure. Use separate test rows to
assess the final rule.

For a single winner, accuracy is the share of correctly classified rows.
Independent empirical multiclass fits can return a binary column for each
class. Those decisions are scored column by column, like multilabel output.
Macro F1 averages over every column, including classes absent from both
predictions and labels on a fold. An absent class contributes zero.
Micro averaging pools the confusion counts first.
