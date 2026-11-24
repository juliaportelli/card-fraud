from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_packaged_model_matches_notebook():
    baseline = pd.read_csv(
        PROJECT_ROOT / "evidence" / "baseline_model_results.csv",
        index_col="model",
    )

    packaged = pd.read_csv(
        PROJECT_ROOT / "evidence" / "packaged_model_results.csv",
        index_col="model",
    )

    metrics = [
        "AUPRC (test)",
        "ROC-AUC (test)",
        "precision@capacity",
        "recall@capacity",
    ]

    for model in ["base", "base + velocity"]:
        for metric in metrics:
            assert abs(
                baseline.loc[model, metric]
                - packaged.loc[model, metric]
            ) < 1e-6, f"Mismatch: {model} / {metric}"