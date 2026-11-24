import numpy as np

from card_fraud.model import precision_at_k


def test_precision_at_k():
    labels = np.array([0, 1, 0, 1, 1])
    scores = np.array([0.1, 0.9, 0.2, 0.8, 0.3])

    precision, recall = precision_at_k(
        labels,
        scores,
        k=2,
    )

    assert precision == 1.0
    assert recall == 2 / 3