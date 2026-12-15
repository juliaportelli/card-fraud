"""Train the given model and record the run in MLflow (Sessions 02 and 06).

    card-fraud-train                               the given 19-feature model
    card-fraud-train --variant base                the base-only model (14 features)
    card-fraud-train --variant no-credit-limit     without credit_limit (task C1)
    card-fraud-train --train-start 2015-05-01      a shorter training window

Every run trains the base-only model as well, because the quality gate
compares the candidate with it. Every run is scored on the frozen 2016
holdout, and the gate decision is recorded with the run, so that
card-fraud-registry registers only runs that passed.

MLFLOW_TRACKING_URI=none trains without tracking (CI, or no server running).
The tracked evidence files of Entry 1 are rewritten only with --write-evidence,
so that routine runs leave the working tree clean and can be registered.
"""

import argparse
import json
import logging
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

from card_fraud.config import load_config
from card_fraud.logging_setup import setup_logging
from card_fraud.model import fit_eval
from card_fraud.operating_point import choose_threshold

logger = logging.getLogger(__name__)

LAST_RUN = "last_run_id"


def git_state(root):
    """(commit, dirty): the code's commit, and whether tracked files differ from it."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=root, text=True, stderr=subprocess.DEVNULL,
        ).strip()
        return commit, bool(dirty)
    except (OSError, subprocess.CalledProcessError):
        return None, None


def git_commit(root):
    """Current commit, so every number in the evidence traces to code."""
    commit, dirty = git_state(root)
    if commit is None:
        return None
    return commit + ("-dirty" if dirty else "")


def tracking_uri(config) -> str:
    return os.environ.get("MLFLOW_TRACKING_URI", config["mlflow"]["tracking_uri"])


def run(variant: str = "velocity", train_start: str | None = None, write_evidence: bool = False):
    from card_fraud.evaluate import gate_decision, score_all
    from card_fraud.features import BASE, VELOCITY
    from card_fraud.pipeline import VARIANTS, data_fingerprints, feature_schema, prepare
    from card_fraud.splits import fingerprint, holdout_capacity

    t_start = time.time()
    config = load_config()
    if train_start:
        config["data"]["train_start"] = None if train_start.lower() == "none" else train_start
    default_run = variant == "velocity" and not config["data"].get("train_start")

    # Read the commit before training overwrites any tracked evidence files.
    commit, dirty = git_state(config["paths"]["project_root"])
    paths = config["paths"]
    dates = config["data"]
    ops = config["operations"]
    threshold = float(ops["threshold"])

    if (config["holdout"]["start"], config["holdout"]["end"]) != (dates["valid_end"], dates["test_end"]):
        logger.warning("holdout dates differ from valid_end/test_end: the test year is not the holdout")

    logger.info("Loading transactions and building the 19 features")
    prep = prepare(config)
    tx, X, y, masks = prep.tx, prep.X, prep.y, prep.masks
    k_test = holdout_capacity(config)
    y_holdout = y.loc[masks["holdout"]].astype(int).values

    # The holdout the run is judged on must be the frozen one.
    holdout_sha = fingerprint(tx, masks["holdout"])
    recorded = (config["holdout"].get("sha256") or "").strip()
    holdout_ok = bool(recorded) and holdout_sha == recorded
    if not holdout_ok:
        logger.warning("Holdout fingerprint %s does not match config.yaml (%s): "
                       "the run cannot pass the gate", holdout_sha[:12], recorded[:12] or "none")

    candidates = [("base", BASE)] if variant == "base" else [("base", BASE), (variant, VARIANTS[variant])]
    models, evaluation, holdout_metrics, p_valid = {}, [], {}, {}
    for name, cols in candidates:
        label = "base + velocity" if name == "velocity" else name
        logger.info("Training %s (%d features)", label, len(cols))
        model, pv, p_test, result = fit_eval(
            X=X, y=y,
            train_mask=masks["train"], valid_mask=masks["valid"], test_mask=masks["holdout"],
            columns=cols, name=label,
            model_params=config["model"], k_test=k_test,
        )
        models[name], p_valid[name] = model, pv
        evaluation.append(result)
        holdout_metrics[name] = score_all(y_holdout, p_test, k_test, threshold)

    results = pd.DataFrame(evaluation).set_index("model")

    # ---- operating point (notebook Section 5), chosen on validation ----
    valid_dates = tx.loc[masks["valid"], "date"]
    valid_days = (valid_dates.max() - valid_dates.min()).days + 1
    operating_point = choose_threshold(
        p=p_valid[variant],
        yv=y.loc[masks["valid"]].astype(int).values,
        amt=tx.loc[masks["valid"], "amount"].abs().values,
        days=valid_days,
        capacity_per_day=ops["analyst_capacity_per_day"],
        review_cost=ops["review_cost_eur"],
        false_decline_cost=ops["false_decline_cost_eur"],
    )
    logger.info(
        "Operating point: threshold %.2f, %.1f alerts/day, "
        "cost EUR %.0f vs EUR %.0f with no model (validation)",
        operating_point["threshold"], operating_point["alerts_per_day"],
        operating_point["cost"], operating_point["no_model_cost"],
    )
    if default_run and not math.isclose(operating_point["threshold"], threshold, abs_tol=1e-9):
        logger.warning(
            "Chosen threshold %.2f differs from the served threshold %.2f "
            "in config.yaml: update config.yaml and record why in an ADR",
            operating_point["threshold"], threshold,
        )

    # ---- the gate, exactly as card-fraud-gate applies it ----
    gate = config["gate"]
    cand, base = holdout_metrics[variant], holdout_metrics["base"]
    passed, reasons = gate_decision(
        cand[gate["metric"]],
        None if variant == "base" else base[gate["metric"]],
        gate,
    )
    if variant == "base" and gate.get("must_beat_base"):
        passed, reasons = False, reasons + ["the base-only model is the gate's reference, not a candidate"]
    passed = passed and holdout_ok
    logger.info("%s %.4f on the holdout, gate %s%s", gate["metric"], cand[gate["metric"]],
                "passed" if passed else "failed", "" if passed else f" ({'; '.join(reasons) or 'holdout changed'})")
    logger.info("Results on the 2016 holdout:\n%s", results.to_string())

    # ---- local files ----
    paths["model_dir"].mkdir(parents=True, exist_ok=True)
    paths["evidence_dir"].mkdir(parents=True, exist_ok=True)
    if default_run:
        joblib.dump(models["base"], paths["model_dir"] / "packaged_base.joblib")
        joblib.dump(models["velocity"], paths["model_dir"] / "packaged_velocity.joblib")
    else:
        suffix = variant + (f"_from_{dates['train_start']}" if dates.get("train_start") else "")
        joblib.dump(models[variant], paths["model_dir"] / f"variant_{suffix}.joblib")
    # Rewriting the tracked evidence files would leave the working tree dirty,
    # and a run from a dirty tree cannot be registered: so it is opt-in.
    if default_run and write_evidence:
        results.to_csv(paths["evidence_dir"] / "packaged_model_results.csv")
        with (paths["evidence_dir"] / "packaged_operating_point.json").open("w", encoding="utf-8") as f:
            json.dump({
                "validation_days": int(valid_days),
                "analyst_capacity_per_day": ops["analyst_capacity_per_day"],
                "review_cost_eur": ops["review_cost_eur"],
                "false_decline_cost_eur": ops["false_decline_cost_eur"],
                **operating_point,
            }, f, indent=4)
        manifest = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "git_commit": None if commit is None else commit + ("-dirty" if dirty else ""),
            "total_runtime_s": round(time.time() - t_start, 1),
            "seed": config["project"]["seed"],
            "dataset_rows": int(len(tx)),
            "feature_count": int(len(BASE + VELOCITY)),
            "test_capacity": int(k_test),
            "model_parameters": config["model"],
            "results": results.to_dict(orient="index"),
        }
        with (paths["evidence_dir"] / "training_manifest.json").open("w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=4)
        logger.info("Evidence files rewritten: commit them before the next run you want to register")

    # ---- MLflow ----
    uri = tracking_uri(config)
    if uri.lower() == "none":
        logger.warning("Tracking is off (MLFLOW_TRACKING_URI=none): this run is not recorded")
        return

    import mlflow
    import mlflow.lightgbm

    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(config["mlflow"]["experiment"])
    cols = VARIANTS[variant]
    run_name = variant + (f" from {dates['train_start']}" if dates.get("train_start") else "")
    with mlflow.start_run(run_name=run_name) as active:
        mlflow.log_params({
            "variant": variant,
            "n_features": len(cols),
            "seed": config["project"]["seed"],
            "train_start": dates.get("train_start") or dates["window_start"],
            "train_end": dates["train_end"],
            "valid_end": dates["valid_end"],
            "holdout_start": config["holdout"]["start"],
            "holdout_end": config["holdout"]["end"],
            "train_rows": int(masks["train"].sum()),
            "train_fraud": int(y.loc[masks["train"]].sum()),
            "holdout_rows": int(masks["holdout"].sum()),
            "capacity_k": int(k_test),
            "threshold": threshold,
            "analyst_capacity_per_day": ops["analyst_capacity_per_day"],
            "review_cost_eur": ops["review_cost_eur"],
            "false_decline_cost_eur": ops["false_decline_cost_eur"],
            **{f"lgb_{k}": v for k, v in config["model"].items()},
        })
        mlflow.log_metrics({
            **{f"holdout_{k}": float(v) for k, v in cand.items()},
            **{f"base_holdout_{k}": float(v) for k, v in base.items()},
            "valid_threshold_chosen": float(operating_point["threshold"]),
            "valid_alerts_per_day": float(operating_point["alerts_per_day"]),
            "valid_cost_eur": float(operating_point["cost"]),
            "valid_no_model_cost_eur": float(operating_point["no_model_cost"]),
        })
        fingerprints = data_fingerprints(config)
        mlflow.set_tags({
            "git_commit": commit or "unknown",
            "git_dirty": "unknown" if dirty is None else str(dirty).lower(),
            "data_sha256_transactions": fingerprints["transactions_data.csv"],
            "data_sha256_labels": fingerprints["train_fraud_labels.json"],
            "holdout_sha256": holdout_sha,
            "holdout_matches_config": str(holdout_ok).lower(),
            "gate_metric": gate["metric"],
            "gate_threshold": str(gate["threshold"]),
            "gate_must_beat_base": str(bool(gate.get("must_beat_base"))).lower(),
            "gate_passed": str(passed).lower(),
            "gate_reasons": "; ".join(reasons) or "none",
            "features": ",".join(cols),
        })
        mlflow.log_dict(feature_schema(X, cols), "feature_schema.json")
        logged = mlflow.lightgbm.log_model(models[variant], name="model")
        mlflow.set_tag("model_uri", logged.model_uri)
        Path(paths["model_dir"] / LAST_RUN).write_text(active.info.run_id)
        logger.info("Run %s recorded in MLflow (%s)", active.info.run_id, uri)


def main(argv=None):
    """Entry point for card-fraud-train: exit code 1 on any failure."""
    from card_fraud.pipeline import VARIANTS

    parser = argparse.ArgumentParser(description="Train the given model and track the run in MLflow.")
    parser.add_argument("--variant", choices=sorted(VARIANTS), default="velocity")
    parser.add_argument("--train-start", help="override data.train_start (YYYY-MM-DD, or 'none')")
    parser.add_argument("--write-evidence", action="store_true",
                        help="rewrite the tracked evidence files of Entry 1 (default run only)")
    args = parser.parse_args(argv)

    setup_logging(os.environ.get("LOG_LEVEL", "INFO"))
    try:
        run(variant=args.variant, train_start=args.train_start, write_evidence=args.write_evidence)
    except Exception:
        logger.exception("Training failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
