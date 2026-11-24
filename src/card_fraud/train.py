
import json
import time
from datetime import datetime, timezone

import joblib
import pandas as pd

from card_fraud.config import load_config
from card_fraud.data import load_window, load_reference_tables
from card_fraud.features import build_features, BASE, VELOCITY
from card_fraud.model import fit_eval


def main():
    config = load_config()
    paths = config["paths"]
    dates = config["data"]

    print("Loading transactions...")

    tx = load_window(
        raw_dir=paths["raw_dir"],
        processed_dir=paths["processed_dir"],
        window_start=dates["window_start"],
        window_end=dates["window_end"],
    )

    cards, users, mcc_names = load_reference_tables(
        paths["raw_dir"]
    )

    print("Building original 19 features...")
    X = build_features(tx, cards)
    y = tx["is_fraud"]

    print("Creating chronological splits...")

    is_lab = y.notna()

    train_end = pd.Timestamp(dates["train_end"])
    valid_end = pd.Timestamp(dates["valid_end"])
    test_end = pd.Timestamp(dates["test_end"])

    tr = is_lab & (tx.date < train_end)

    va = (
        is_lab
        & (tx.date >= train_end)
        & (tx.date < valid_end)
    )

    te = (
        is_lab
        & (tx.date >= valid_end)
        & (tx.date < test_end)
    )

    test_days = (test_end - valid_end).days

    k_test = (
        test_days
        * config["operations"]["analyst_capacity_per_day"]
    )

    print(
        f"Training: {tr.sum():,} | "
        f"Validation: {va.sum():,} | "
        f"Test: {te.sum():,}"
    )

    models = {}
    evaluation = []

    for name, cols in [
        ("base", BASE),
        ("base + velocity", BASE + VELOCITY),
    ]:
        print(f"\nTraining {name}...")

        model, p_valid, p_test, result = fit_eval(
            X=X,
            y=y,
            train_mask=tr,
            valid_mask=va,
            test_mask=te,
            columns=cols,
            name=name,
            model_params=config["model"],
            k_test=k_test,
        )

        models[name] = model
        evaluation.append(result)

    results = pd.DataFrame(evaluation).set_index("model")

    print("\nPackaged model results:")
    print(results.to_string())

    paths["model_dir"].mkdir(
        parents=True, exist_ok=True
    )
    paths["evidence_dir"].mkdir(
        parents=True, exist_ok=True
    )

    joblib.dump(
        models["base"],
        paths["model_dir"] / "packaged_base.joblib",
    )

    joblib.dump(
        models["base + velocity"],
        paths["model_dir"] / "packaged_velocity.joblib",
    )

    results.to_csv(
        paths["evidence_dir"] / "packaged_model_results.csv"
    )

    manifest = {
        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "seed": config["project"]["seed"],
        "dataset_rows": int(len(tx)),
        "feature_count": int(len(BASE + VELOCITY)),
        "test_capacity": int(k_test),
        "model_parameters": config["model"],
        "results": results.to_dict(orient="index"),
    }

    with (
        paths["evidence_dir"] / "training_manifest.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=4)

    print("\nModels and evidence saved successfully.")


if __name__ == "__main__":
    main()
