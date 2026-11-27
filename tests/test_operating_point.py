import json
from pathlib import Path

import numpy as np
import pytest

from card_fraud.operating_point import choose_threshold, expected_cost, psi

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_expected_cost_counts_each_cost():
    p = np.array([0.9, 0.9, 0.1, 0.1])
    y = np.array([1, 0, 1, 0])
    amt = np.array([100.0, 50.0, 80.0, 20.0])

    cost, alerts, missed, false_alerts = expected_cost(
        p, y, amt, thr=0.5, review_cost=3.0, false_decline_cost=15.0
    )

    # missed fraud 80 + 2 alerts x 3 + 1 false alert x 15
    assert cost == pytest.approx(80 + 6 + 15)
    assert (alerts, missed, false_alerts) == (2, 1, 1)


def test_choose_threshold_respects_capacity():
    p = np.array([0.9, 0.8, 0.7, 0.03, 0.03])
    y = np.array([1, 0, 1, 0, 0])
    amt = np.array([1000.0, 10.0, 1000.0, 10.0, 10.0])

    # 5 transactions over 1 day, capacity 2 a day: at most 2 alerts allowed
    result = choose_threshold(
        p, y, amt, days=1, capacity_per_day=2,
        review_cost=3.0, false_decline_cost=15.0,
    )

    assert result["alerts"] <= 2
    assert result["no_model_cost"] == pytest.approx(2000.0)


def test_choose_threshold_fails_loudly_when_nothing_fits():
    p = np.full(100, 0.99)
    y = np.zeros(100, dtype=int)
    amt = np.ones(100)

    with pytest.raises(ValueError):
        choose_threshold(p, y, amt, days=1, capacity_per_day=1,
                         review_cost=3.0, false_decline_cost=15.0)


def test_psi_is_zero_for_the_same_distribution_and_grows_with_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 10_000)

    assert psi(ref, ref) == pytest.approx(0.0, abs=1e-9)
    assert psi(ref, rng.normal(1, 1, 10_000)) > 0.25


def test_packaged_operating_point_matches_notebook():
    """card-fraud-train reproduces the notebook's Section 5 operating point."""
    packaged_path = PROJECT_ROOT / "evidence" / "packaged_operating_point.json"
    if not packaged_path.exists():
        pytest.skip("run card-fraud-train to create packaged_operating_point.json")

    notebook = json.loads(
        (PROJECT_ROOT / "evidence" / "operating_point.json").read_text(encoding="utf-8")
    )
    packaged = json.loads(packaged_path.read_text(encoding="utf-8"))

    assert packaged["threshold"] == pytest.approx(notebook["selected_threshold"])
    assert packaged["cost"] == pytest.approx(notebook["validation_cost"], abs=0.01)
    assert packaged["no_model_cost"] == pytest.approx(notebook["validation_no_model_cost"], abs=0.01)
    assert packaged["alerts_per_day"] == pytest.approx(notebook["validation_alerts_per_day"])
