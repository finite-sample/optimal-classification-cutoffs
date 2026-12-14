"""Run with python benchmarks/held_out.py DIRECTORY containing the UCI archives."""

import csv
import sys
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

from optimal_cutoffs import Average, Task, optimize_thresholds


def datasets(root):
    """Retain all rows and encode labels in column order."""
    with ZipFile(root / "110.zip") as archive:
        data = np.loadtxt(archive.open("yeast.data"), dtype=str)
        yield "yeast", data[:, 1:-1].astype(float), data[:, -1]
    with ZipFile(root / "30.zip") as archive:
        data = np.loadtxt(archive.open("cmc.data"), delimiter=",")
        yield "cmc", data[:, :-1], data[:, -1]
    with ZipFile(root / "186.zip") as archive:
        for color in ("red", "white"):
            data = np.loadtxt(
                archive.open(f"winequality-{color}.csv"), delimiter=";", skiprows=1
            )
            yield color, data[:, :-1], data[:, -1]


def evaluate(x, y, seed, calibrated, diagnostics):
    """Pool predictions across test folds before scoring sparse classes."""
    groups = np.unique(x, axis=0, return_inverse=True)[1]
    outer = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    folds = [idx for _, idx in outer.split(x, y, groups)]
    methods = ("argmax", "independent", "auto")
    pred = {m: np.full_like(y, -1) for m in methods}
    elapsed = {m: [] for m in methods}
    gains = []
    probs = np.zeros((len(y), len(np.unique(y))))
    inner_missing = 0
    rare = np.bincount(y).argmin()
    for i, test in enumerate(folds):
        tune = folds[(i + 1) % 5]
        train = np.concatenate([folds[(i + j) % 5] for j in (2, 3, 4)])
        if set(groups[test]) & set(groups[tune]):
            raise ValueError("Test and cutoff groups overlap")
        if set(groups[train]) & set(groups[np.r_[test, tune]]):
            raise ValueError("Training groups overlap held-out groups")
        forest = RandomForestClassifier(n_estimators=100, random_state=seed)
        model = forest
        if calibrated:
            inner = StratifiedGroupKFold(3, shuffle=True, random_state=seed)
            splits = list(inner.split(x[train], y[train], groups[train]))
            for a, b in splits:
                if set(groups[train[a]]) & set(groups[train[b]]):
                    raise ValueError("Calibration groups overlap")
                inner_missing += int(len(np.unique(y[train[a]])) < probs.shape[1])
            model = CalibratedClassifierCV(
                forest,
                method="sigmoid",
                cv=splits,
                ensemble=False,  # pyright: ignore[reportArgumentType]
            )
        model.fit(x[train], y[train])
        np.testing.assert_array_equal(model.classes_, np.unique(y))
        p = np.asarray(model.predict_proba(x[tune]))
        q = np.asarray(model.predict_proba(x[test]))
        probs[test] = q
        pred["argmax"][test] = q.argmax(1)
        scores = {}
        for method in methods[1:] if i % 2 else methods[:0:-1]:
            start = perf_counter()
            fit = optimize_thresholds(
                None,  # pyright: ignore[reportArgumentType]
                p,
                mode="expected",
                task=Task.MULTICLASS,
                metric="f1",
                average=Average.MACRO,
                method=method,
            )
            elapsed[method].append(1000 * (perf_counter() - start))
            pred[method][test] = fit.predict(q)
            selected = np.eye(p.shape[1])[fit.predict(p)]
            denom = p.sum(axis=0) + selected.sum(axis=0)
            expected = 2 * (selected * p).sum(axis=0) / np.where(denom, denom, 1)
            scores[method] = expected.mean()
            np.testing.assert_allclose(fit.score, scores[method], rtol=0, atol=1e-10)
        gains.append(scores["auto"] - scores["independent"])
        if gains[-1] < -1e-10:
            raise ValueError("Joint search lost the independent starting score")
    for method, labels in pred.items():
        if np.any(labels < 0):
            raise ValueError("Missing prediction")
        f1 = f1_score(y, labels, average="macro")
        counts = np.bincount(y[labels == y], minlength=y.max() + 1)
        np.testing.assert_allclose(
            f1,
            np.mean(
                2
                * counts
                / (np.bincount(y) + np.bincount(labels, minlength=len(counts)))
            ),
        )
        diagnostics.append((method, np.bincount(labels, minlength=len(counts)), counts))
        yield [
            method,
            f1,
            np.mean(labels == y),
            np.mean(labels[y == rare] == rare),
            np.median(elapsed[method]) if method != "argmax" else "",
            np.mean(gains) if method == "auto" else "",
            np.mean(labels != pred["independent"]),
            np.mean(np.sum((probs - np.eye(probs.shape[1])[y]) ** 2, axis=1)),
            inner_missing,
        ]


def main(root):
    """Emit a paired record for every method, dataset and seed."""
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "task",
            "n",
            "rare_n",
            "seed",
            "calibrated",
            "method",
            "f1",
            "accuracy",
            "rare_recall",
            "median_ms",
            "fit_gain",
            "changed",
            "brier",
            "missing_inner",
        ]
    )
    with (root / "classes.csv").open("w", newline="") as stream:
        classes = csv.writer(stream, lineterminator="\n")
        classes.writerow(
            [
                "task",
                "seed",
                "calibrated",
                "method",
                "label",
                "actual",
                "predicted",
                "correct",
            ]
        )
        run(root, writer, classes)


def run(root, writer, classes):
    """Record class counts so class-specific effects are recoverable."""
    for task, x, raw in datasets(root):
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite predictors")
        y = np.unique(raw, return_inverse=True)[1]
        for seed in range(3):
            for calibrated in (True, False):
                diagnostics = []
                for row in evaluate(x, y, seed, calibrated, diagnostics):
                    writer.writerow(
                        [task, len(y), np.bincount(y).min(), seed, calibrated, *row]
                    )
                for method, predicted, correct in diagnostics:
                    for k, label in enumerate(np.unique(raw)):
                        classes.writerow(
                            [
                                task,
                                seed,
                                calibrated,
                                method,
                                label,
                                (y == k).sum(),
                                predicted[k],
                                correct[k],
                            ]
                        )
                sys.stdout.flush()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
