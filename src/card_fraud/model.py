import time

import lightgbm as lgb
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
)


def precision_at_k(y_true, scores, k):
    """Calculate precision and recall for the top k scores."""
    import numpy as np

    order = np.argsort(-scores)[:k]
    selected = np.asarray(y_true)[order]

    precision = selected.mean()
    recall = selected.sum() / np.asarray(y_true).sum()

    return float(precision), float(recall)


def fit_eval(
    X: pd.DataFrame,
    y: pd.Series,
    train_mask: pd.Series,
    valid_mask: pd.Series,
    test_mask: pd.Series,
    columns: list[str],
    name: str,
    model_params: dict,
    k_test: int,
):
    """Train and evaluate the original LightGBM model."""
    t1 = time.time()

    model = lgb.LGBMClassifier(**model_params)

    y_train = y.loc[train_mask].astype(int)
    y_test = y.loc[test_mask].astype(int)

    model.fit(X.loc[train_mask, columns], y_train)

    p_valid = model.predict_proba(
        X.loc[valid_mask, columns]
    )[:, 1]

    p_test = model.predict_proba(
        X.loc[test_mask, columns]
    )[:, 1]

    precision, recall = precision_at_k(
        y_test,
        p_test,
        k_test,
    )

    result = {
        "model": name,
        "AUPRC (test)": average_precision_score(y_test, p_test),
        "ROC-AUC (test)": roc_auc_score(y_test, p_test),
        "precision@capacity": precision,
        "recall@capacity": recall,
        "fit_s": time.time() - t1,
    }

    return model, p_valid, p_test, result