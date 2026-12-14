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
actual labels. Pool the held-out predictions across five folds so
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

## Results for 4.0.0

Macro F1 averages each class's F1 equally. Accuracy gives each observation
equal weight. Joint search improved the first measure and reduced the second
on average in every task. All values below are on a 0–100 scale and changes
are joint minus independent. Ranges describe three repeats with different
splits and forest seeds, not confidence intervals.

| Task | Rows | Highest probability | Independent | Joint | F1 change | Repeat range | Accuracy change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CMC | 1,473 | 50.30 | 50.30 | 50.66 | +0.36 | +0.06 to +0.62 | −0.77 |
| Red wine | 1,599 | 27.44 | 27.43 | 30.00 | +2.57 | +2.08 to +3.13 | −2.40 |
| White wine | 4,898 | 25.90 | 25.94 | 28.88 | +2.94 | +2.66 to +3.09 | −1.85 |
| Yeast | 1,484 | 56.34 | 55.90 | 56.03 | +0.13 | −1.13 to +0.81 | −0.72 |
| Equal-task mean | | 40.00 | 39.89 | 41.39 | +1.50 | | −1.43 |

The planned criterion passed counting any positive mean as a win.
Only two tasks cleared one point individually. Both came from the same
wine study and together supplied 92% of the net gain. Excluding wine
leaves +0.24 points (exploratory). On yeast, simply choosing the highest
probability beat joint search by 0.31 points on average. With uncalibrated
forests the average change versus independent was +1.70 F1 and −1.78 accuracy.

The fitted probability-based score rose by 2.28 points on average. It uses
estimated counts on cutoff rows. The table uses observed outcomes on different
rows. A better fitted score cannot guarantee better predictions. This study
does not test empirical tuning, establish an effect of imbalance, or measure
performance on new domains.

## Which classes changed?

These follow-up checks use the [class counts](held_out_classes.csv) and
[repeat results](held_out_results.csv). For white wine rated 7, seed 0,
independent cutoffs predicted 533 positives and got 278 of the 880 actual
positives right. Joint cutoffs predicted 818 and got 394 right. That adds
116 hits and 169 false positives. F1 rose from 39.35 to 46.41 because
recall rose enough to offset lower precision.

Across repeats, white wine rating 4 gained 11.25 F1 points and the most
common rating, 6, lost 2.48. Neither cutoff method correctly identified
any of the five white wines rated 9 or the ten red wines rated 3. Yeast
ERL recall held at 80% on average but F1 fell from 80.00 to 71.11.
The rarest classes did not consistently benefit.

The calibrated forest had lower mean squared probability error (summed
over classes, the Brier score) than the raw forest only on CMC. Calibration
here describes the fitting procedure, not a guarantee. Every inner training
split included all classes. Mean of median cutoff fit times across calibrated
runs was 21.5 ms for joint and 1.2 ms for independent on this machine.
Other jobs overlapped, so treat timing as approximate.

## Reproduce

Run from the repository root with the locked development dependencies.
The archives come from UCI [Yeast](https://archive.ics.uci.edu/dataset/110/yeast),
[Contraceptive Method Choice](https://archive.ics.uci.edu/dataset/30/contraceptive+method+choice)
and [Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality).

```sh
uv sync --frozen --group dev
d=$(mktemp -d)
base=https://archive.ics.uci.edu/static/public
curl -fsSL "$base/110/yeast.zip" -o "$d/110.zip"
curl -fsSL "$base/30/contraceptive+method+choice.zip" -o "$d/30.zip"
curl -fsSL "$base/186/wine+quality.zip" -o "$d/186.zip"
.venv/bin/python benchmarks/held_out.py "$d" > "$d/results.csv"
.venv/bin/python benchmarks/held_out_summary.py "$d/results.csv"
```
