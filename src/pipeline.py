"""
pipeline.py
-----------
End-to-end run: raw CSV -> features -> volatility regimes -> walk-forward
directional-probability models -> a single JSON payload consumed by the
frontend dashboard (frontend/data.js).

Run from the project root:
    python -m src.pipeline
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .features import build_features
from .regime import classify_regime, regime_transition_stats
from .model import walk_forward_predict

ROOT = Path(__file__).resolve().parent.parent
DATA_CSV = ROOT / "data" / "banknifty_daily.csv"
OUT_JSON = ROOT / "frontend" / "data.js"


def run():
    raw = pd.read_csv(DATA_CSV)
    feat = build_features(raw)
    feat["regime"] = classify_regime(feat)

    results, metrics, importances = walk_forward_predict(feat)

    merged = feat.merge(results[["date", "lr_prob_up", "rf_prob_up"]], on="date", how="left")
    regime_stats = regime_transition_stats(feat["regime"])

    # ---- build the compact JSON payload the frontend actually needs ----
    def r(x, nd=4):
        return None if pd.isna(x) else round(float(x), nd)

    series = []
    for _, row in merged.iterrows():
        series.append({
            "date": row["date"].strftime("%Y-%m-%d"),
            "close": r(row["close"], 2),
            "ret_1d": r(row["ret_1d"], 5),
            "vol_20d": r(row["vol_20d"], 3),
            "regime": row["regime"] if pd.notna(row["regime"]) else None,
            "rsi_14": r(row["rsi_14"], 2),
            "sma_20": r(row["sma_20"], 2),
            "sma_50": r(row["sma_50"], 2),
            "lr_prob_up": r(row["lr_prob_up"], 4),
            "rf_prob_up": r(row["rf_prob_up"], 4),
        })

    latest = merged.dropna(subset=["rf_prob_up"]).iloc[-1]
    latest_signal = {
        "date": latest["date"].strftime("%Y-%m-%d"),
        "close": r(latest["close"], 2),
        "regime": latest["regime"],
        "vol_20d": r(latest["vol_20d"], 2),
        "rsi_14": r(latest["rsi_14"], 2),
        "lr_prob_up": r(latest["lr_prob_up"], 4),
        "rf_prob_up": r(latest["rf_prob_up"], 4),
        "ensemble_prob_up": r((latest["lr_prob_up"] + latest["rf_prob_up"]) / 2, 4),
    }

    payload = {
        "meta": {
            "instrument": "BANKNIFTY (synthetic daily data — see README)",
            "n_days": int(len(merged)),
            "date_start": merged["date"].min().strftime("%Y-%m-%d"),
            "date_end": merged["date"].max().strftime("%Y-%m-%d"),
            "initial_train_size": 500,
            "note": "Educational baseline models. Not investment advice.",
        },
        "series": series,
        "latest_signal": latest_signal,
        "model_metrics": metrics,
        "feature_importance": importances,
        "regime_stats": regime_stats,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        f.write("window.BANKNIFTY_DATA = ")
        json.dump(payload, f, allow_nan=False)
        f.write(";\n")

    print("Wrote", OUT_JSON)
    print(json.dumps({"latest_signal": latest_signal, "model_metrics": metrics}, indent=2))


if __name__ == "__main__":
    run()
