"""Reanalyze the six original demo inputs against a single exam-score source."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

FEATURES = [
    "Hours_Studied", "Attendance", "Sleep_Hours", "Previous_Scores",
    "Tutoring_Sessions", "Physical_Activity",
]
TARGET = "Exam_Score"
EXPECTED_HASH = "e8df8c4148ef83fb295ca1c092f2c6ee15272c0a8e3018b769a788ab50e96e97"


def analyze(source: Path, output: Path) -> dict:
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    frame = pd.read_csv(source)
    columns = frame[[*FEATURES, TARGET]].apply(pd.to_numeric, errors="raise")
    if tuple(frame.shape) != (6607, 20) or columns.isna().any().any():
        raise ValueError("Expected the 6,607-row source with complete demo inputs and scores.")
    if frame.duplicated().any() or not np.isfinite(columns.to_numpy()).all():
        raise ValueError("The input contains duplicate rows or non-finite numeric values.")

    X_train, X_test, y_train, y_test = train_test_split(
        columns[FEATURES], columns[TARGET], test_size=0.20, random_state=42
    )
    models = {
        "Training median": DummyRegressor(strategy="median"),
        "Linear regression": LinearRegression(),
        "Random forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=42),
    }
    evaluations = {}
    for label, model in models.items():
        prediction = model.fit(X_train, y_train).predict(X_test)
        evaluations[label] = {
            "mae_score_points": float(mean_absolute_error(y_test, prediction)),
            "r2": float(r2_score(y_test, prediction)),
        }
    results = {
        "source": "https://www.kaggle.com/datasets/lainguyn123/student-performance-factors",
        "input_sha256": digest,
        "matches_archived_copy": digest == EXPECTED_HASH,
        "source_rows": len(frame),
        "source_columns": len(frame.columns),
        "predictors": FEATURES,
        "target": TARGET,
        "observed_score_range": [int(columns[TARGET].min()), int(columns[TARGET].max())],
        "scores_above_100": int(columns[TARGET].gt(100).sum()),
        "training_rows": len(y_train),
        "holdout_rows": len(y_test),
        "evaluations": evaluations,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    draw(evaluations, output / "exam-score-models.png")
    return results


def draw(evaluations: dict, path: Path) -> None:
    paper, ink, green = "#f8f5ed", "#192e23", "#215644"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13})
    fig, ax = plt.subplots(figsize=(8.3, 4.2), layout="constrained", facecolor=paper)
    ax.set_facecolor(paper)
    names = list(evaluations)
    values = [metrics["mae_score_points"] for metrics in evaluations.values()]
    ax.set_axisbelow(True)
    ax.barh(names, values, color=["#889691", green, "#487965"], height=0.54)
    ax.set_xlim(0, max(values) * 1.2)
    ax.invert_yaxis()
    ax.grid(axis="x", color="#d6ded5", linewidth=0.8)
    ax.set_xlabel("Mean absolute error (exam-score points)", labelpad=9, color=ink)
    ax.set_title("How closely can six inputs predict exam scores?", loc="left", pad=17,
                 color=ink, fontweight="bold", fontsize=16)
    ax.tick_params(length=0, colors=ink, pad=7)
    for index, value in enumerate(values):
        ax.text(value + max(values) * .025, index, f"{value:.2f}", va="center", color=ink,
                fontweight="bold")
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.savefig(path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Original StudentPerformanceFactors.csv")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    print(json.dumps(analyze(args.csv, args.out), indent=2))
