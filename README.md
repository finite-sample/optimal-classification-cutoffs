<!-- py-canon:title:start -->
# optimal-classification-cutoffs: choose the cutoff that maximizes F1 or minimizes cost
<!-- py-canon:title:end -->

[![Python application](https://github.com/finite-sample/optimal-classification-cutoffs/actions/workflows/ci.yml/badge.svg)](https://github.com/finite-sample/optimal-classification-cutoffs/actions/workflows/ci.yml)
[![Downloads](https://pepy.tech/badge/optimal-classification-cutoffs)](https://pepy.tech/project/optimal-classification-cutoffs)
[![Documentation](https://img.shields.io/badge/docs-github.io-blue)](https://finite-sample.github.io/optimal-classification-cutoffs/)
[![PyPI version](https://img.shields.io/pypi/v/optimal-classification-cutoffs.svg)](https://pypi.org/project/optimal-classification-cutoffs/)
[![Python](https://img.shields.io/pypi/pyversions/optimal-classification-cutoffs.svg)](https://pypi.org/project/optimal-classification-cutoffs/)

Choose a classification cutoff from labeled validation data, tune F1 from calibrated probabilities, or choose actions from a cost matrix. The package takes scores from a model you already trained.

## Installation

Use Python 3.13 or later.

```bash
python -m pip install optimal-classification-cutoffs
```

## Choose a binary cutoff

These five validation rows include two positives below 0.5. A cutoff between 0.30 and 0.32 separates all five labels. The fitted rule uses 0.31.

```python
import numpy as np
from optimal_cutoffs import optimize_thresholds

y_valid = np.array([0, 1, 0, 1, 1])
p_valid = np.array([0.10, 0.32, 0.30, 0.48, 0.85])
fit = optimize_thresholds(y_valid, p_valid, metric="f1")

print(round(fit.threshold, 2))  # 0.31
print(fit.predict(np.array([0.20, 0.40, 0.90])))  # [0 1 1]
print(fit.summary())
```

The default rule uses `>`. Pass `comparison=">="` to include equality. Equal scores stay together. The binary F1 search sorts once and checks the attainable splits. Evaluate the chosen rule on separate test data. The score in the summary describes the rows used to fit the cutoff.

## Assign exactly one class per row

When you have calibrated probabilities, `mode="expected"` computes F1 from expected counts. Macro F1 gives each class equal weight. On the middle row below, the first two classes compete for the same observation.

```python
import numpy as np
from optimal_cutoffs import optimize_thresholds

p = np.array(
    [
        [0.80, 0.10, 0.10],
        [0.45, 0.40, 0.15],
        [0.10, 0.10, 0.80],
    ]
)
fit = optimize_thresholds(None, p, mode="expected")
print(fit.predict(p))  # [0 1 2]
print(round(fit.diagnostics["independent_score"], 6))  # 0.508919
print(round(fit.score, 6))  # 0.653780
print(fit.diagnostics["optimality"])  # global
```

Independent cutoffs give the middle row to class 0. Joint search raises the first cutoff to 0.45, so class 1 wins. The highest probability among qualifying classes wins each row. If none qualify, the highest probability overall wins. Keep columns in the same order for prediction.

| Search method | When to use it |
| --- | --- |
| `auto` | Default for expected multiclass macro and weighted F-beta. Checks small grids exhaustively and uses two starting points on larger grids. |
| `independent` | Fit each class separately when fitting time matters most. |
| `coord_ascent` | Adjust one cutoff at a time even on small grids. The solution can be local. |
| `exact` | Require the best cutoff vector on these rows. Raises an error above the work limit. |

The [joint search guide](https://finite-sample.github.io/optimal-classification-cutoffs/joint_cutoffs.html) explains the limits, benchmark and bound on possible improvement. This objective differs from averaging F1 over possible true labels. If several labels can apply to one row, use `task="multilabel"`.

## Migrating independent multiclass predictions

Earlier versions returned a binary matrix when fitting empirical multiclass
cutoffs independently. This includes `method="independent"`, macro or weighted
`sort_scan` and `minimize`, and automatic independent scans such as
`metric="precision"`.
Those fits now return one class index per row.
If your code used `predict(p).argmax(axis=1)`, use `predict(p)` directly.
When several classes qualify, their probabilities determine the winner.
When none qualify, the largest probability wins.

For empirical multiclass macro or weighted F1, `comparison=">="` used to
switch the default from largest margin to independent cutoffs. To keep
those predictions, pass `method="independent", comparison=">="` explicitly.
For the default largest-margin rule, omit `comparison`.

To keep separate decisions, supply a binary target matrix and select
`task="multilabel"`. In this example the labels are zero-based class indices
in the same order as the probability columns.

```python
import numpy as np
from optimal_cutoffs import optimize_thresholds

y = np.array([0, 1, 2])
p = np.array([[0.8, 0.1, 0.1], [0.45, 0.4, 0.15], [0.1, 0.1, 0.8]])
single = optimize_thresholds(y, p, task="multiclass", method="independent")
targets = np.eye(p.shape[1], dtype=int)[y]
separate = optimize_thresholds(targets, p, task="multilabel", method="independent")

print(single.predict(p).tolist())  # [0, 1, 2]
print(separate.predict(p).shape)  # (3, 3)
```

## Choose actions by cost

Rows of the cost matrix represent true classes. Columns represent actions. Here a missed positive costs five times as much as a false alarm. On the first row, predicting positive costs 0.80 in expectation and predicting negative costs 1.00.

```python
import numpy as np
from optimal_cutoffs import optimize_decisions

p = np.array([[0.80, 0.20], [0.40, 0.60]])
fit = optimize_decisions(p, cost_matrix=[[0, 1], [5, 0]])
print(fit.predict(p))  # [1 1]
print(round(fit.score, 2))  # 0.6
```

With calibrated binary probabilities and equal error costs, 0.5 minimizes expected cost even when one class is rare. Different costs or a different objective can change the decision.

## Inspect a result

Both functions return an `OptimizationResult`. Use `predict()` to apply the rule, `summary()` for a readable report and `to_dict()` for a record of the fit. The dictionary omits the prediction function. Check `fit.method` for the search and `fit.rule` for the prediction rule. Multiclass prediction always returns one winner, including after independent scans. Check `metric` before comparing scores. Lower expected cost is better, while higher F1 or expected utility is better.

See the [user guide](https://finite-sample.github.io/optimal-classification-cutoffs/user_guide.html) for weights, cross-validation and API organization, and the [change log](https://github.com/finite-sample/optimal-classification-cutoffs/blob/master/CHANGELOG.md) for changes to reported scores.
