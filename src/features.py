"""
features.py
-----------
Rolling-window feature engineering on daily OHLCV data.

All features are computed causally (only using information available up to
and including day t) so they are safe to feed into a next-day prediction
model without look-ahead leakage.
"""

import numpy as np
import pandas as pd


def rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def macd_hist(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.Series:
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    return macd_line - signal_line


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    df must have columns: date, open, high, low, close, volume
    Returns a new dataframe with engineered features, indexed by date.
    """
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    out = out.sort_values("date").reset_index(drop=True)

    out["ret_1d"] = out["close"].pct_change()
    out["log_ret_1d"] = np.log(out["close"] / out["close"].shift(1))

    # --- rolling volatility regimes (annualized, %) ---
    for w in (10, 20, 50):
        out[f"vol_{w}d"] = out["log_ret_1d"].rolling(w).std() * np.sqrt(252) * 100

    # --- momentum / trend ---
    for w in (5, 10, 20):
        out[f"mom_{w}d"] = out["close"].pct_change(w) * 100

    out["sma_20"] = out["close"].rolling(20).mean()
    out["sma_50"] = out["close"].rolling(50).mean()
    out["sma_200"] = out["close"].rolling(200).mean()
    out["dist_sma20_pct"] = (out["close"] / out["sma_20"] - 1) * 100
    out["dist_sma50_pct"] = (out["close"] / out["sma_50"] - 1) * 100
    out["sma20_gt_sma50"] = (out["sma_20"] > out["sma_50"]).astype(int)

    # --- oscillators ---
    out["rsi_14"] = rsi(out["close"], 14)
    out["macd_hist"] = macd_hist(out["close"])

    # --- Bollinger %B (20d, 2 std) ---
    mid = out["close"].rolling(20).mean()
    std = out["close"].rolling(20).std()
    upper, lower = mid + 2 * std, mid - 2 * std
    out["bb_pctb"] = (out["close"] - lower) / (upper - lower)

    # --- volume behaviour ---
    out["vol_chg_20d"] = out["volume"].rolling(20).mean().pct_change(20) * 100
    out["vol_zscore_20d"] = (out["volume"] - out["volume"].rolling(20).mean()) / out["volume"].rolling(20).std()

    # --- realized range / true range as a volatility proxy ---
    prev_close = out["close"].shift(1)
    tr = pd.concat([
        out["high"] - out["low"],
        (out["high"] - prev_close).abs(),
        (out["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    out["atr_14"] = tr.rolling(14).mean() / out["close"] * 100

    # --- prediction target: next-day direction (1 = up, 0 = down/flat) ---
    out["target_up"] = (out["close"].shift(-1) > out["close"]).astype(int)

    return out


FEATURE_COLUMNS = [
    "vol_10d", "vol_20d", "vol_50d",
    "mom_5d", "mom_10d", "mom_20d",
    "dist_sma20_pct", "dist_sma50_pct", "sma20_gt_sma50",
    "rsi_14", "macd_hist", "bb_pctb",
    "vol_chg_20d", "vol_zscore_20d", "atr_14",
]
