"""
regime.py
---------
Classifies each trading day into a volatility regime (Low / Medium / High)
based on the 20-day realized (annualized) volatility, using EXPANDING
quantile thresholds so the classification at day t never uses future
information (no look-ahead leakage).
"""

import numpy as np
import pandas as pd

MIN_HISTORY = 100  # days of history required before we trust the quantiles


def classify_regime(df: pd.DataFrame, vol_col: str = "vol_20d") -> pd.Series:
    vol = df[vol_col]
    q33 = vol.expanding(min_periods=MIN_HISTORY).quantile(0.33)
    q66 = vol.expanding(min_periods=MIN_HISTORY).quantile(0.66)

    regime = pd.Series(index=df.index, dtype=object)
    regime[:] = np.nan

    valid = vol.notna() & q33.notna()
    regime.loc[valid & (vol <= q33)] = "Low"
    regime.loc[valid & (vol > q33) & (vol <= q66)] = "Medium"
    regime.loc[valid & (vol > q66)] = "High"
    return regime


def regime_transition_stats(regimes: pd.Series) -> dict:
    """Simple diagnostics: how long regimes tend to persist, and next-day
    transition probabilities out of each regime (useful context for the
    dashboard's 'what usually happens next' panel)."""
    clean = regimes.dropna()
    counts = clean.value_counts().to_dict()

    trans = pd.DataFrame({"cur": clean.values[:-1], "nxt": clean.values[1:]})
    trans_matrix = (
        trans.groupby("cur")["nxt"]
        .value_counts(normalize=True)
        .unstack(fill_value=0)
        .reindex(index=["Low", "Medium", "High"], columns=["Low", "Medium", "High"], fill_value=0)
    )

    # average run length per regime
    run_lengths = {"Low": [], "Medium": [], "High": []}
    cur_regime, cur_len = None, 0
    for r in clean:
        if r == cur_regime:
            cur_len += 1
        else:
            if cur_regime is not None:
                run_lengths[cur_regime].append(cur_len)
            cur_regime, cur_len = r, 1
    if cur_regime is not None:
        run_lengths[cur_regime].append(cur_len)

    avg_run = {k: (float(np.mean(v)) if v else 0.0) for k, v in run_lengths.items()}

    return {
        "counts": counts,
        "transition_matrix": trans_matrix.round(3).to_dict(),
        "avg_run_length_days": avg_run,
    }
