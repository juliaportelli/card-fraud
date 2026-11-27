"""Operating point and drift helpers from the Task 02 notebook.

``expected_cost`` and the threshold search are the notebook's Section 5 code,
with the cost parameters passed in instead of read from globals. ``psi`` is
the notebook's Section 7 code, unchanged.
"""

import numpy as np

# The notebook searches these thresholds (Section 5).
THRESHOLD_GRID = np.linspace(0.02, 0.98, 97)


def expected_cost(p, yv, amt, thr, review_cost, false_decline_cost):
    """Cost of alerting at ``thr``: missed fraud + review time + false declines.

    Returns (cost, alerts, missed, false_alerts).
    """
    p, yv, amt = np.asarray(p), np.asarray(yv), np.asarray(amt)
    alert = p >= thr
    missed = (~alert) & (yv == 1)
    false_alert = alert & (yv == 0)
    return (
        amt[missed].sum()
        + review_cost * alert.sum()
        + false_decline_cost * false_alert.sum(),
        alert.sum(),
        missed.sum(),
        false_alert.sum(),
    )


def choose_threshold(
    p,
    yv,
    amt,
    days,
    capacity_per_day,
    review_cost,
    false_decline_cost,
    thresholds=THRESHOLD_GRID,
):
    """Cheapest threshold whose alert volume fits the analysts' capacity.

    Same rule as the notebook: among thresholds with at most
    ``capacity_per_day`` alerts a day, take the one with the lowest cost.
    """
    rows = []
    for thr in thresholds:
        cost, alerts, missed, false_alerts = expected_cost(
            p, yv, amt, thr, review_cost, false_decline_cost
        )
        rows.append((float(thr), float(cost), int(alerts), int(missed),
                     int(false_alerts), alerts / days))

    feasible = [r for r in rows if r[5] <= capacity_per_day]
    if not feasible:
        raise ValueError("No threshold keeps alerts within capacity")

    best = min(feasible, key=lambda r: r[1])
    no_model_cost = float(np.asarray(amt)[np.asarray(yv) == 1].sum())

    return {
        "threshold": best[0],
        "cost": best[1],
        "alerts": best[2],
        "missed": best[3],
        "false_alerts": best[4],
        "alerts_per_day": best[5],
        "no_model_cost": no_model_cost,
    }


def psi(ref, cur, bins=10):
    """Population stability index of ``cur`` against ``ref`` (quantile bins)."""
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref) + 1e-6
    c = np.histogram(cur, edges)[0] / len(cur) + 1e-6
    return float(np.sum((c - r) * np.log(c / r)))
