# Does joint search improve held-out macro F1?

Plan recorded before running comparisons. The simulated search examples and
release checks were already known. These are four convenient public tasks,
not a random sample of applications. Satellite was unavailable at the attempted
URL. Use all complete rows from UCI Yeast (drop protein ID), Contraceptive
Method Choice (CMC, original numeric coding), and Wine Quality (red and white
separately, treat ratings as classes). Fail on missing values.

For seeds 0, 1 and 2, partition each task into five roughly stratified folds,
keeping identical predictors together. Rotate test fold i and cutoff fold
(i + 1) mod 5. Fit a 100-tree random forest on the other three folds.
Use three-fold sigmoid calibration within training, also grouping duplicates.
Compare with an uncalibrated forest as a sensitivity check. All decisions see
the same probabilities within each model and split. No test labels enter fitting.

Primary contrast is auto minus independent in expected mode, evaluated using
actual labels. Pool the five held-out predictions per row across folds so
each observation contributes once per repeat. Compute F1 per class, giving
zero for an unpredicted class, then average equally over classes, repeats
and finally tasks. Also compare highest probability, accuracy, rarest-class
recall (first label on ties), cutoff fitting time and the fitted objective.
Report split sensitivity as the range across repeats. Overlapping samples
preclude treating repeats as independent evidence. No population inference.

Call the gain practically promising here if calibrated auto gains at least
one macro F1 percentage point on average over independent and wins on at
least three tasks. A drop against highest probability weakens the case for
using cutoffs at all. Check that auto retains the independent objective on
the cutoff rows and independently recompute macro F1 from confusion counts.
