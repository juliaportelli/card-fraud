import numpy as np
import pytest

from card_fraud.model import fit_eval, precision_at_k

SMALL_PARAMS = {
    "n_estimators": 20,
    "learning_rate": 0.1,
    "num_leaves": 7,
    "min_child_samples": 5,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "random_state": 3217,
    "verbose": -1,
}


def test_precision_at_k():
    labels = np.array([0, 1, 0, 1, 1])
    scores = np.array([0.1, 0.9, 0.2, 0.8, 0.3])

    precision, recall = precision_at_k(labels, scores, k=2)

    assert precision == 1.0
    assert recall == 2 / 3


def test_training_smoke_and_determinism(synthetic_training_data):
    """Training runs, gives valid probabilities, and the same seed

    gives the same model (the fresh-copy result depends on this).
    """
    X, y, train, valid, test = synthetic_training_data

    runs = [
        fit_eval(
            X=X, y=y,
            train_mask=train, valid_mask=valid, test_mask=test,
            columns=["a", "b"], name="smoke",
            model_params=SMALL_PARAMS, k_test=10,
        )
        for _ in range(2)
    ]

    (_, _, p_test_a, result_a), (_, _, p_test_b, result_b) = runs

    assert len(p_test_a) == int(test.sum())
    assert ((p_test_a >= 0) & (p_test_a <= 1)).all()
    assert p_test_a == pytest.approx(p_test_b)
    assert result_a["AUPRC (test)"] == pytest.approx(result_b["AUPRC (test)"])
