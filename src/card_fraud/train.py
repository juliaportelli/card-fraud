
import json
import logging
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

import joblib
import pandas as pd

from card_fraud.config import load_config
from card_fraud.data import load_window, load_reference_tables
from card_fraud.features import build_features, BASE, VELOCITY
from card_fraud.logging_setup import setup_logging
from card_fraud.model import fit_eval
from card_fraud.operating_point import choose_threshold

logger = logging.getLogger(__name__)


def git_commit(root):
    """Current commit, so every number in the evidence traces to code."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=root, text=True, stderr=subprocess.DEVNULL,
        ).strip()
        return commit + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def run():
    t_start = time.time()
    config = load_config()
    # Read the commit before training overwrites any tracked evidence files.
    commit = git_commit(config["paths"]["project_root"])
    paths = config["paths"]
    dates = config["data"]

    logger.info("Loading transactions")

    tx = load_window(
        raw_dir=paths["raw_dir"],
        processed_dir=paths["processed_dir"],
        window_start=dates["window_start"],
        window_end=dates["window_end"],
    )

    cards, users, mcc_names = load_reference_tables(
        paths["raw_dir"]
    )

    logger.info("Building the original 19 features")
    X = build_features(tx, cards)
    y = tx["is_fraud"]

    logger.info("Creating chronological splits")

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

    logger.info(
        "Training: %d | Validation: %d | Test: %d",
        tr.sum(), va.sum(), te.sum(),
    )

    models = {}
    evaluation = []

    for name, cols in [
        ("base", BASE),
        ("base + velocity", BASE + VELOCITY),
    ]:
        logger.info("Training %s", name)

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

        if name == "base + velocity":
            p_valid_velocity = p_valid

    results = pd.DataFrame(evaluation).set_index("model")

    # ---- operating point (notebook Section 5), chosen on validation ----
    ops = config["operations"]
    valid_dates = tx.loc[va, "date"]
    valid_days = (valid_dates.max() - valid_dates.min()).days + 1

    operating_point = choose_threshold(
        p=p_valid_velocity,
        yv=y.loc[va].astype(int).values,
        amt=tx.loc[va, "amount"].abs().values,
        days=valid_days,
        capacity_per_day=ops["analyst_capacity_per_day"],
        review_cost=ops["review_cost_eur"],
        false_decline_cost=ops["false_decline_cost_eur"],
    )

    logger.info(
        "Operating point: threshold %.2f, %.1f alerts/day, "
        "cost EUR %.0f vs EUR %.0f with no model (validation)",
        operating_point["threshold"],
        operating_point["alerts_per_day"],
        operating_point["cost"],
        operating_point["no_model_cost"],
    )

    if not math.isclose(
        operating_point["threshold"], float(ops["threshold"]), abs_tol=1e-9
    ):
        logger.warning(
            "Chosen threshold %.2f differs from the served threshold %.2f "
            "in config.yaml: update config.yaml and record why in an ADR",
            operating_point["threshold"],
            float(ops["threshold"]),
        )

    logger.info("Packaged model results:\n%s", results.to_string())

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

    with (
        paths["evidence_dir"] / "packaged_operating_point.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(
            {
                "validation_days": int(valid_days),
                "analyst_capacity_per_day": ops["analyst_capacity_per_day"],
                "review_cost_eur": ops["review_cost_eur"],
                "false_decline_cost_eur": ops["false_decline_cost_eur"],
                **operating_point,
            },
            file,
            indent=4,
        )

    manifest = {
        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "git_commit": commit,
        "total_runtime_s": round(time.time() - t_start, 1),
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

    logger.info("Models and evidence saved")



def main():
    """Entry point for card-fraud-train: exit code 1 on any failure."""
    setup_logging(os.environ.get("LOG_LEVEL", "INFO"))

    try:
        run()
    except Exception:
        logger.exception("Training failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
