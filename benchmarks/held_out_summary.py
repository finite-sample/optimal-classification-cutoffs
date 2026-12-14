"""Summarize the CSV that held_out.py writes to standard output."""

import sys

import pandas as pd


def summarize(frame):
    """Compute contrasts within each repeat before averaging over tasks."""
    for calibrated, rows in frame.groupby("calibrated"):
        paired = (
            rows.pivot(
                index=["task", "seed"], columns="method", values=["f1", "accuracy"]
            )
            * 100
        )
        if paired.isna().any().any() or paired.shape != (12, 6):
            raise ValueError("Expected three methods on four tasks and three seeds")
        metrics = paired["f1"].copy()
        metrics["gain"] = metrics.auto - metrics.independent
        metrics["accuracy_change"] = (
            paired["accuracy"]["auto"] - paired["accuracy"]["independent"]
        )
        tasks = metrics.groupby("task")
        table = tasks.mean()
        table.loc["Mean"] = table.mean()
        table["min_gain"] = tasks.gain.min()
        table["max_gain"] = tasks.gain.max()
        wins = int((tasks.gain.mean() > 0).sum())
        passed = table.loc["Mean", "gain"] >= 1 and wins >= 3
        sys.stdout.write(
            f"Calibrated={calibrated}, wins={wins}, meets criterion={passed}\n"
            f"{table.round(3).to_string()}\n"
        )


if __name__ == "__main__":
    summarize(pd.read_csv(sys.argv[1]))
