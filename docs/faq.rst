Common questions
================

Does class imbalance invalidate 0.5?
------------------------------------

No. For calibrated probabilities and equal error costs, 0.5 minimizes
expected error. Class imbalance can affect calibration and the cutoff
that maximizes F1. See :doc:`advanced` for unequal costs.

Why can two cutoffs have the same score?
----------------------------------------

Moving a binary cutoff inside a gap between observed scores leaves the
predictions unchanged. Future scores may fall inside that gap.
Use the same comparison at prediction time. Equal scores move together.

Can a class receive no predictions?
-----------------------------------

Yes. A class can qualify on several rows and lose every time another
qualifying class has a higher probability. :doc:`joint_cutoffs` shows
how joint search can change that outcome. It does not guarantee that
each class wins a row.

Is a reported optimum a guarantee for future data?
--------------------------------------------------

No. An exact search is optimal for a particular set of rows, decision
rule and objective. A local search may leave room for improvement.
Use independent labels to measure performance on future cases.

What if fitting takes too long?
-------------------------------

Compare ``method="independent"`` with ``"auto"`` on validation data for
expected multiclass F-beta. More classes make joint search expensive.
Averaging cutoffs from separate batches can give different decisions
from fitting all rows together.

Where can I add a metric?
-------------------------

See :doc:`api/metrics` for the confusion-count interface. Expected mode
supports F1 and F-beta. Use empirical mode for a registered custom metric.
