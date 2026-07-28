"""
model.py
--------
Baseline directional-probability models, evaluated walk-forward (expanding
window, retrained periodically) so every prediction is genuinely
out-of-sample -- no information from day t+1 onward ever touches the
training set used to predict day t+1.

Two baselines are trained:
  - Logistic Regression (linear baseline, interpretable coefficients)
  - Random Forest (captures non-linear interactions, gives feature importance)

This is intentionally simple ("baseline") -- the point of the project is a
transparent, reproducible scaffold for directional-probability and
volatility-regime research, not a claim of alpha.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score, confusion_matrix

from .features import FEATURE_COLUMNS

INITIAL_TRAIN_SIZE = 500   # ~2 years before we start scoring out-of-sample
RETRAIN_EVERY = 20         # retrain every ~1 trading month


def walk_forward_predict(df: pd.DataFrame):
    """
    Returns:
      results_df: dataframe aligned to df's index with columns
                  lr_prob_up, rf_prob_up (NaN before the model starts scoring)
      metrics: dict of out-of-sample metrics for both models
      feature_importance: dict of RF feature importances (trained on full data)
    """
    data = df.dropna(subset=FEATURE_COLUMNS + ["target_up"]).copy()
    X_all = data[FEATURE_COLUMNS].values
    y_all = data["target_up"].values
    n = len(data)

    lr_prob = np.full(n, np.nan)
    rf_prob = np.full(n, np.nan)

    if n <= INITIAL_TRAIN_SIZE + 5:
        raise ValueError("Not enough rows after feature warm-up to run walk-forward evaluation.")

    lr, rf, scaler = None, None, None
    for t in range(INITIAL_TRAIN_SIZE, n - 1):
        if (t - INITIAL_TRAIN_SIZE) % RETRAIN_EVERY == 0 or lr is None:
            X_train, y_train = X_all[:t], y_all[:t]
            scaler = StandardScaler().fit(X_train)
            X_train_s = scaler.transform(X_train)

            lr = LogisticRegression(max_iter=1000, C=1.0)
            lr.fit(X_train_s, y_train)

            rf = RandomForestClassifier(
                n_estimators=300, max_depth=4, min_samples_leaf=20,
                random_state=42, n_jobs=-1,
            )
            rf.fit(X_train, y_train)

        x_next = X_all[t + 1 - 1: t + 1]  # the row used to predict day t+1's move (features known at close of day t)
        # NOTE: features at row t already encode info known at close of day t;
        # target_up at row t = whether day t+1 closes higher. So we predict
        # using X_all[t] for y_all[t].
        x_now = X_all[t: t + 1]
        lr_prob[t] = lr.predict_proba(scaler.transform(x_now))[0, 1]
        rf_prob[t] = rf.predict_proba(x_now)[0, 1]

    results = data[["date", "close", "target_up"]].copy()
    results["lr_prob_up"] = lr_prob
    results["rf_prob_up"] = rf_prob

    metrics = {}
    for name, prob_col in (("logistic_regression", "lr_prob_up"), ("random_forest", "rf_prob_up")):
        mask = results[prob_col].notna()
        y_true = results.loc[mask, "target_up"]
        y_prob = results.loc[mask, prob_col]
        y_pred = (y_prob >= 0.5).astype(int)
        cm = confusion_matrix(y_true, y_pred).tolist()
        metrics[name] = {
            "n_predictions": int(mask.sum()),
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
            "baseline_up_rate": round(float(y_true.mean()), 4),
            "confusion_matrix": {"labels": ["down", "up"], "matrix": cm},
        }

    # final full-sample RF fit purely for a stable feature-importance ranking
    scaler_full = StandardScaler().fit(X_all)
    rf_full = RandomForestClassifier(
        n_estimators=400, max_depth=4, min_samples_leaf=20, random_state=42, n_jobs=-1
    ).fit(X_all, y_all)
    importances = dict(zip(FEATURE_COLUMNS, rf_full.feature_importances_.round(4).tolist()))
    importances = dict(sorted(importances.items(), key=lambda kv: -kv[1]))

    return results, metrics, importances
