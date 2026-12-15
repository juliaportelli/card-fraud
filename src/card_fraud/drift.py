"""Monthly drift and backfilled performance, on one time axis (Entry 2, task 5).

    card-fraud-drift                     score 2016-2018 with models/packaged_velocity.joblib
    card-fraud-drift --model-uri models:/card_fraud@champion

The model is frozen with its threshold and run over the stream as if it were
in production (notebook Section 7). Two clocks:

- now:   PSI of the inputs that matter (channel, merchant region, amount) and
         of the score, against the training months; alerts a day;
- later: precision and recall at the threshold, which exist only once the
         chargebacks arrive (label_delay_days after the month ends).

A month with no confirmed fraud has an undefined recall, not a recall of 0.

Writes evidence/drift_monthly.csv and evidence/drift_vs_recall.png and, when
tracking is on, records both in an MLflow run of the experiment
"<experiment>_monitoring", with the model and the commit.
"""

import argparse
import math
import logging
import os
import sys

import numpy as np
import pandas as pd

from card_fraud.config import load_config
from card_fraud.features import merchant_region
from card_fraud.logging_setup import setup_logging
from card_fraud.operating_point import psi

logger = logging.getLogger(__name__)

EPS = 1e-6

# Categorical palette, slots 1-4 in fixed order (validated reference palette).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def psi_categorical(ref: pd.Series, cur: pd.Series) -> float:
    """PSI between the category shares of two samples."""
    cats = sorted(set(ref.unique()) | set(cur.unique()))
    r = ref.value_counts(normalize=True).reindex(cats, fill_value=0).values + EPS
    c = cur.value_counts(normalize=True).reindex(cats, fill_value=0).values + EPS
    return float(np.sum((c - r) * np.log(c / r)))


def monthly_table(tx: pd.DataFrame, scores: np.ndarray, config: dict) -> pd.DataFrame:
    """One row per month of the stream: drift now, performance later."""
    mon = config["monitoring"]
    thr = float(config["operations"]["threshold"])
    capacity = config["operations"]["analyst_capacity_per_day"]
    frame = pd.DataFrame({
        "date": tx["date"].values,
        "amount": tx["amount"].values,
        "use_chip": tx["use_chip"].astype(str).values,
        "region": tx["merchant_state"].astype(str).map(merchant_region).values,
        "is_fraud": tx["is_fraud"].values,
        "score": scores,
    })
    ref = frame[(frame.date >= pd.Timestamp(mon["reference_start"]))
                & (frame.date < pd.Timestamp(mon["reference_end"]))]
    stream = frame[(frame.date >= pd.Timestamp(mon["stream_start"]))
                   & (frame.date < pd.Timestamp(mon["stream_end"]))]
    rows = []
    for month, cur in stream.groupby(stream.date.dt.to_period("M")):
        days = month.days_in_month
        alert = cur.score >= thr
        labelled = cur.is_fraud.notna()
        y = cur.loc[labelled, "is_fraud"].astype(int)
        a = alert[labelled]
        fraud = int(y.sum())
        tp = int((a & (y == 1)).sum())
        frauds = cur[labelled & (cur.is_fraud == 1)]
        rows.append({
            "month": str(month),
            "transactions": len(cur),
            "alerts": int(alert.sum()),
            "alerts_per_day": alert.sum() / days,
            "over_capacity": bool(alert.sum() / days > capacity),
            "psi_score": psi(ref.score.values, cur.score.values),
            "psi_amount": psi(ref.amount.values, cur.amount.values),
            "psi_use_chip": psi_categorical(ref.use_chip, cur.use_chip),
            "psi_merchant_region": psi_categorical(ref.region, cur.region),
            "online_share": float((cur.region == "online").mean()),
            "foreign_share": float((cur.region == "foreign").mean()),
            "labelled": int(labelled.sum()),
            "fraud_confirmed": fraud,
            "fraud_online_share": float((frauds.region == "online").mean()) if fraud else np.nan,
            "fraud_foreign_share": float((frauds.region == "foreign").mean()) if fraud else np.nan,
            # Undefined (NaN) when no fraud is confirmed, or nothing was alerted.
            "recall_at_threshold": tp / fraud if fraud else np.nan,
            # With no fraud confirmed, every alert counts as wrong: precision would
            # read 0 although the labels, not the model, are missing.
            "precision_at_threshold": tp / int(a.sum()) if (a.sum() and fraud) else np.nan,
            "labels_complete_on": str((month.end_time + pd.Timedelta(days=mon["label_delay_days"])).date()),
        })
    return pd.DataFrame(rows)


def _no_label_spans(x, undefined):
    """Consecutive months with no confirmed fraud, as (start, end) dates."""
    spans, begin = [], None
    for i, flag in enumerate(undefined):
        if flag and begin is None:
            begin = i
        if begin is not None and (not flag or i == len(undefined) - 1):
            last = i if flag else i - 1
            spans.append((x[begin] - pd.Timedelta(days=15), x[last] + pd.Timedelta(days=15)))
            begin = None
    return spans


def plot(table: pd.DataFrame, config: dict, path, model_label: str):
    """Three panels on one time axis (never two y-scales on one panel):
    drift of the inputs and the score, alerts a day, backfilled performance."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mon = config["monitoring"]
    capacity = config["operations"]["analyst_capacity_per_day"]
    x = pd.PeriodIndex(table.month, freq="M").to_timestamp()
    fig, (top, middle, bottom) = plt.subplots(
        3, 1, figsize=(11, 9.5), sharex=True, gridspec_kw={"height_ratios": [1.2, 0.8, 1]},
    )

    # 1. Now: PSI of the inputs and of the score.
    lines = [("psi_score", "score"), ("psi_use_chip", "channel"),
             ("psi_merchant_region", "merchant region"), ("psi_amount", "amount")]
    for (col, label), color in zip(lines, SERIES):
        top.plot(x, table[col], color=color, linewidth=2, label=label)
    for level, name in [(mon["psi_warning"], "warning"), (mon["psi_alarm"], "alarm")]:
        top.axhline(level, color=MUTED, linewidth=1, linestyle="--")
        top.text(x[-1], level, f"{name} {level:.2f} ", color=MUTED, va="bottom", ha="right", fontsize=9)
    top.set_ylim(0, max(mon["psi_alarm"], float(table[[c for c, _ in lines]].max().max())) * 1.15)
    top.set_ylabel("PSI vs Jan-Oct 2015", color=TEXT)
    top.set_title("Now: drift of the inputs and of the score", loc="left", fontsize=11, color=TEXT)
    top.legend(frameon=False, ncol=4, loc="upper left", fontsize=9)
    flat = float(table[["psi_use_chip", "psi_merchant_region", "psi_amount"]].max().max())
    top.text(x[len(x) // 2], top.get_ylim()[1] * 0.04,
             f"channel, merchant region and amount stay below {math.ceil(flat * 1000) / 1000:.3f}: the lines overlap at 0",
             color=MUTED, fontsize=8, ha="center", va="bottom")

    # 2. Now: alerts a day.
    middle.plot(x, table["alerts_per_day"], color=SERIES[0], linewidth=2, marker="o", markersize=4)
    middle.axhline(capacity, color=MUTED, linewidth=1, linestyle="--")
    middle.text(x[-1], capacity, f"analyst capacity {capacity}/day ", color=MUTED, va="bottom",
                ha="right", fontsize=9)
    middle.set_ylim(0, capacity * 1.15)
    middle.set_ylabel("alerts a day", color=TEXT)
    middle.set_title(f"Now: alerts a day at threshold {config['operations']['threshold']}",
                     loc="left", fontsize=11, color=TEXT)

    # 3. Later: backfilled performance; months with no confirmed fraud are shaded, not drawn as 0.
    for col, label, color in [("recall_at_threshold", "recall", SERIES[0]),
                              ("precision_at_threshold", "precision", SERIES[1])]:
        bottom.plot(x, table[col], color=color, linewidth=2, marker="o", markersize=4, label=label)
    undefined = table["fraud_confirmed"].eq(0).values
    for i, (a, b) in enumerate(_no_label_spans(x, undefined)):
        bottom.axvspan(a, b, color=GRID, alpha=0.7, linewidth=0,
                       label="no fraud confirmed: undefined" if i == 0 else None)
    bottom.set_ylim(-0.05, 1.05)
    bottom.set_ylabel(f"at threshold {config['operations']['threshold']}", color=TEXT)
    bottom.set_title(f"Later: backfilled performance (labels complete {mon['label_delay_days']} days "
                     "after each month)", loc="left", fontsize=11, color=TEXT)
    bottom.legend(frameon=False, ncol=3, loc="upper right", fontsize=9)

    for ax in (top, middle, bottom):
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=9)
        ax.axvline(pd.Timestamp("2017-01-01"), color=MUTED, linewidth=1, linestyle=":")
    middle.text(pd.Timestamp("2017-01-01"), middle.get_ylim()[1],
                " 2017: fraud mechanism changes (data card)", color=MUTED, fontsize=8, va="top")
    fig.suptitle(f"Frozen model {model_label} over the {mon['stream_start'][:4]}-"
                 f"{int(mon['stream_end'][:4]) - 1} stream", x=0.01, ha="left", fontsize=12, color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Monthly drift and backfilled performance.")
    parser.add_argument("--model-uri", default="models/packaged_velocity.joblib",
                        help="a local model file, or models:/card_fraud@champion")
    args = parser.parse_args(argv)

    setup_logging(os.environ.get("LOG_LEVEL", "INFO"))
    config = load_config()

    from card_fraud.api import load_model, model_columns
    from card_fraud.pipeline import prepare
    from card_fraud.train import git_commit, tracking_uri

    commit = git_commit(config["paths"]["project_root"])
    try:
        model, label = load_model(args.model_uri, config)
    except Exception:
        logger.exception("Cannot load the model %s: run card-fraud-train first", args.model_uri)
        sys.exit(1)
    prep = prepare(config)
    columns = model_columns(model)
    logger.info("Scoring %d transactions with %s", len(prep.tx), label)
    scores = model.predict_proba(prep.X[columns])[:, 1]

    table = monthly_table(prep.tx, scores, config)
    evidence = config["paths"]["evidence_dir"]
    evidence.mkdir(parents=True, exist_ok=True)
    csv_path, png_path = evidence / "drift_monthly.csv", evidence / "drift_vs_recall.png"
    table.to_csv(csv_path, index=False, float_format="%.4f")
    plot(table, config, png_path, label)
    print(table[["month", "alerts_per_day", "psi_score", "psi_use_chip", "psi_merchant_region",
                 "psi_amount", "fraud_confirmed", "recall_at_threshold"]].to_string(index=False))
    logger.info("Wrote %s and %s", csv_path, png_path)

    uri = tracking_uri(config)
    if uri.lower() != "none":
        import mlflow
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(config["mlflow"]["experiment"] + "_monitoring")
        with mlflow.start_run(run_name=f"drift {label}") as active:
            mlflow.set_tags({"model": label, "git_commit": commit or "unknown"})
            mlflow.log_params({k: v for k, v in config["monitoring"].items()})
            mlflow.log_artifact(str(csv_path))
            mlflow.log_artifact(str(png_path))
            logger.info("Monitoring run %s recorded in MLflow", active.info.run_id)


if __name__ == "__main__":
    main()
