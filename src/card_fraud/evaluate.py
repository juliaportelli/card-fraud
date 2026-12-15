"""The quality gate (Session 05).

    card-fraud-gate                  train, then score the frozen 2016 holdout
    card-fraud-gate --split random   the notebook's Trap 3: labelled 2015-2016
                                     rows shuffled 70/30, for comparison

The gate trains the given model exactly as card-fraud-train does (it reuses
fit_eval unchanged), scores it, and compares one metric with a threshold. It
never tunes anything: it only says whether this model may ship.

Exit codes:
    0  pass
    1  below the threshold, or no better than the base-only model
    2  the frozen holdout has changed, has no fingerprint, or the split is broken
    3  the data could not be loaded
"""

import argparse
import json
import logging
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

from card_fraud.config import load_config
from card_fraud.logging_setup import setup_logging
from card_fraud.model import fit_eval, precision_at_k
from card_fraud.pipeline import VARIANTS, prepare
from card_fraud.splits import check_split, fingerprint, holdout_capacity

logger = logging.getLogger(__name__)

METRIC_NAMES = [
    "precision_at_capacity",
    "recall_at_capacity",
    "auprc",
    "roc_auc",
    "accuracy_at_threshold",
]


# ---- metrics -----------------------------------------------------------------

def score_all(y, p, k: int, threshold: float) -> dict:
    """Every metric, so the choice of gate metric is visible."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    precision, recall = precision_at_k(y, p, k)
    flagged = p >= threshold
    return {
        "precision_at_capacity": precision,
        "recall_at_capacity": recall,
        "auprc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "accuracy_at_threshold": float((flagged == (y == 1)).mean()),
        "alerts_at_threshold": int(flagged.sum()),
    }


def baselines(y, k: int) -> dict:
    """What a model with no skill would score on these rows."""
    y = np.asarray(y).astype(int)
    prevalence = float(y.mean())
    return {
        # Alerting on k random transactions: precision is the fraud rate.
        "precision_at_capacity_random_alerts": prevalence,
        "recall_at_capacity_random_alerts": float(k / len(y)),
        # Never alerting at all.
        "accuracy_never_alert": 1.0 - prevalence,
        "auprc_random": prevalence,
        "fraud_rate": prevalence,
    }


def _top_k(scores: np.ndarray, k: int) -> np.ndarray:
    if k >= len(scores):
        return np.arange(len(scores))
    return np.argpartition(-scores, k - 1)[:k]


def bootstrap_interval(y, p, metric: str, k: int, threshold: float,
                       rounds: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95 % bootstrap interval: how far the metric could move on another
    sample of the same size, with the same capacity k."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    n = len(y)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(rounds):
        rows = rng.integers(0, n, n)
        ys, ps = y[rows], p[rows]
        if metric == "precision_at_capacity":
            values.append(ys[_top_k(ps, k)].mean())
        elif metric == "recall_at_capacity":
            if ys.sum():
                values.append(ys[_top_k(ps, k)].sum() / ys.sum())
        elif metric == "auprc":
            values.append(average_precision_score(ys, ps))
        elif metric == "roc_auc":
            if 0 < ys.sum() < n:
                values.append(roc_auc_score(ys, ps))
        elif metric == "accuracy_at_threshold":
            values.append(((ps >= threshold) == (ys == 1)).mean())
        else:
            raise ValueError(f"Unknown metric {metric!r}")
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def gate_decision(value: float, base_value: float | None, gate: dict) -> tuple[bool, list[str]]:
    """Pass only if the metric meets the threshold and, if required,
    beats the base-only model trained in the same run."""
    reasons = []
    if value < gate["threshold"]:
        reasons.append(f"{gate['metric']} {value:.4f} is below the threshold {gate['threshold']:.4f}")
    if gate.get("must_beat_base") and base_value is not None and value <= base_value:
        reasons.append(
            f"{gate['metric']} {value:.4f} is no better than the base-only model ({base_value:.4f})"
        )
    return (not reasons), reasons


def track(config: dict, experiment: str, run_name: str, params: dict, metrics: dict,
          tags: dict, artifact) -> str | None:
    """Record a result in MLflow, so every number traces to a run (Entry 2 rule).
    Never decides anything: if tracking is off or the server is down, the
    result stands and only a warning is logged."""
    uri = os.environ.get("MLFLOW_TRACKING_URI", config["mlflow"]["tracking_uri"])
    if uri.lower() == "none":
        return None
    try:
        import mlflow
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(experiment)
        with mlflow.start_run(run_name=run_name) as active:
            mlflow.log_params(params)
            mlflow.log_metrics({k: float(v) for k, v in metrics.items() if v == v})
            mlflow.set_tags(tags)
            mlflow.log_artifact(str(artifact))
            logger.info("Recorded in MLflow as run %s (experiment %s)", active.info.run_id, experiment)
            return active.info.run_id
    except Exception as err:
        logger.warning("Result not recorded in MLflow (%s): the gate decision is unaffected", err)
        return None


# ---- the two splits ------------------------------------------------------------

def run_holdout(prep, config, columns):
    """Train on the training window, score the frozen 2016 holdout."""
    k = holdout_capacity(config)
    out = {}
    for name, cols in [("base", VARIANTS["base"]), ("candidate", columns)]:
        _, _, p_holdout, _ = fit_eval(
            X=prep.X, y=prep.y,
            train_mask=prep.masks["train"],
            valid_mask=prep.masks["valid"],
            test_mask=prep.masks["holdout"],
            columns=cols, name=name,
            model_params=config["model"], k_test=k,
        )
        out[name] = p_holdout
    y = prep.y.loc[prep.masks["holdout"]].astype(int).values
    label = (
        f"frozen holdout {config['holdout']['start']} to {config['holdout']['end']} "
        f"({len(y):,} labelled rows, {int(y.sum()):,} fraud)"
    )
    return y, out["base"], out["candidate"], k, label


def run_random(prep, config, columns):
    """Notebook Trap 3: shuffle the labelled 2015-2016 rows 70/30."""
    h = config["holdout"]
    pool = prep.y.notna() & (prep.tx.date < pd.Timestamp(h["end"]))
    idx = prep.tx.index[pool]
    train_idx, test_idx = train_test_split(
        idx, test_size=config["gate"]["random_test_size"],
        random_state=config["project"]["seed"],
    )
    train = pd.Series(False, index=prep.tx.index)
    test = pd.Series(False, index=prep.tx.index)
    train.loc[train_idx] = True
    test.loc[test_idx] = True
    # Same share of transactions reviewed as on the holdout (k / holdout rows),
    # so the two precisions at capacity are comparable.
    k_holdout = holdout_capacity(config)
    k = int(round(k_holdout * len(test_idx) / int(prep.masks["holdout"].sum())))
    out = {}
    for name, cols in [("base", VARIANTS["base"]), ("candidate", columns)]:
        _, _, p_test, _ = fit_eval(
            X=prep.X, y=prep.y,
            train_mask=train, valid_mask=test, test_mask=test,
            columns=cols, name=name,
            model_params=config["model"], k_test=k,
        )
        out[name] = p_test
    y = prep.y.loc[test].astype(int).values
    label = (
        f"random {int(config['gate']['random_test_size'] * 100)} % of labelled 2015-2016 rows "
        f"({len(y):,} rows, {int(y.sum()):,} fraud), k = {k:,} (same review share as the holdout)"
    )
    return y, out["base"], out["candidate"], k, label


# ---- command -------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(description="Score the model and apply the quality gate.")
    parser.add_argument("--split", choices=["holdout", "random"], default="holdout")
    parser.add_argument("--variant", choices=sorted(VARIANTS), default="velocity",
                        help="the model to gate (default: the given 19-feature model)")
    args = parser.parse_args(argv)

    setup_logging(os.environ.get("LOG_LEVEL", "INFO"))
    config = load_config()
    gate = config["gate"]
    threshold = float(config["operations"]["threshold"])

    # Read the commit before this command writes any evidence file.
    from card_fraud.train import git_commit
    commit = git_commit(config["paths"]["project_root"])

    # 3. The data: a missing or unreadable file is neither a weak model nor a moved goalpost.
    try:
        prep = prepare(config)
    except Exception:
        logger.exception("Cannot run the gate: the data could not be loaded")
        sys.exit(3)

    # 2. The goalposts: refuse to run if the frozen holdout has changed.
    expected = (config["holdout"].get("sha256") or "").strip()
    actual = fingerprint(prep.tx, prep.masks["holdout"])
    if not expected:
        logger.error("No holdout fingerprint in config.yaml: run card-fraud-holdout freeze once")
        sys.exit(2)
    if actual != expected:
        logger.error("Holdout fingerprint changed: expected %s, found %s", expected[:12], actual[:12])
        sys.exit(2)
    problems = check_split(prep.tx, prep.masks, config)
    for problem in problems:
        logger.error("The split is broken: %s", problem)
    if problems:
        sys.exit(2)

    # 1. Train exactly as card-fraud-train does, then score.
    columns = VARIANTS[args.variant]
    runner = run_holdout if args.split == "holdout" else run_random
    y, p_base, p_cand, k, label = runner(prep, config, columns)

    metrics = score_all(y, p_cand, k, threshold)
    base_metrics = score_all(y, p_base, k, threshold)
    base = baselines(y, k)
    name = gate["metric"]
    low, high = bootstrap_interval(
        y, p_cand, name, k, threshold,
        rounds=int(gate["bootstrap_rounds"]), seed=config["project"]["seed"],
    )
    passed, reasons = gate_decision(metrics[name], base_metrics[name], gate)

    print(f"Scored on the {label}")
    print(f"  {'metric':<24}{args.variant:>12}{'base-only':>12}")
    for metric in METRIC_NAMES:
        print(f"  {metric:<24}{metrics[metric]:>12.4f}{base_metrics[metric]:>12.4f}")
    print(f"  alerts at threshold {threshold:<4}{metrics['alerts_at_threshold']:>12,}"
          f"{base_metrics['alerts_at_threshold']:>12,}")
    print(f"  no-skill baselines: precision at capacity {base['precision_at_capacity_random_alerts']:.4f} "
          f"(random alerts), accuracy {base['accuracy_never_alert']:.4f} (never alert)")
    print(f"  interval  {low:.4f} to {high:.4f}  95 % bootstrap interval for {name} "
          f"({gate['bootstrap_rounds']} rounds)")

    result = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": commit,
        "split": args.split,
        "variant": args.variant,
        "scored_on": label,
        "rows": int(len(y)),
        "fraud": int(y.sum()),
        "capacity_k": int(k),
        "threshold_score": threshold,
        "holdout_sha256": actual,
        "gate": {**gate, "passed": passed, "reasons": reasons},
        "metrics": metrics,
        "base_only_metrics": base_metrics,
        "no_skill_baselines": base,
        "interval_95": {"metric": name, "low": low, "high": high},
    }
    evidence = config["paths"]["evidence_dir"]
    evidence.mkdir(parents=True, exist_ok=True)
    out = evidence / f"gate_{args.split}.json"
    out.write_text(json.dumps(result, indent=4), encoding="utf-8")
    logger.info("Gate result written to %s", out)
    track(
        config, config["mlflow"]["experiment"] + "_gate", f"gate {args.split} {args.variant}",
        params={"split": args.split, "variant": args.variant, "rows": int(len(y)),
                "fraud": int(y.sum()), "capacity_k": int(k), "threshold_score": threshold,
                "gate_metric": name, "gate_threshold": gate["threshold"],
                "bootstrap_rounds": gate["bootstrap_rounds"]},
        metrics={**{f"{m}": v for m, v in metrics.items()},
                 **{f"base_{m}": v for m, v in base_metrics.items()},
                 f"{name}_interval_low": low, f"{name}_interval_high": high},
        tags={"git_commit": commit or "unknown", "holdout_sha256": actual,
              "gate_passed": str(passed).lower(), "scored_on": label},
        artifact=out,
    )

    if args.split == "random":
        # The random split is for comparison only; it never blocks a release.
        print(f"GATE (for comparison only): {name} {metrics[name]:.4f} "
              f"{'meets' if passed else 'does not meet'} the rule")
        sys.exit(0)
    if not passed:
        for reason in reasons:
            print(f"GATE FAIL: {reason}")
        sys.exit(1)
    extra = (f" and beats the base-only model ({base_metrics[name]:.4f})"
             if gate.get("must_beat_base") else "")
    print(f"GATE PASS: {name} {metrics[name]:.4f} meets {gate['threshold']:.4f}{extra}")
    sys.exit(0)


if __name__ == "__main__":
    main()
