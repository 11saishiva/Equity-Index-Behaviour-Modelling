"""
generate_data.py
-----------------
Produces a synthetic-but-realistic Bank Nifty daily OHLCV series.

Why synthetic data?
This environment has no network access to NSE/exchange data feeds, so we
simulate a series that reproduces the statistical fingerprints real index
data has: volatility clustering (GARCH-like), regime shifts (calm / choppy /
stressed), fat-tailed daily returns, and mild autocorrelation in trend.

To use REAL data instead: replace the output CSV
(data/banknifty_daily.csv) with your own file containing the columns
date, open, high, low, close, volume, and re-run the pipeline
(src/pipeline.py). Nothing downstream cares how the CSV was produced.
"""

import numpy as np
import pandas as pd

np.random.seed(42)

N_DAYS = 1500  # ~6 years of trading days
START_PRICE = 35000.0
START_DATE = "2019-01-01"

# ---- 1. Simulate a regime-switching volatility path (GARCH(1,1)-like) ----
omega, alpha, beta = 2e-6, 0.08, 0.88   # variance persistence
sigma2 = np.zeros(N_DAYS)
sigma2[0] = 1e-4
eps = np.random.standard_t(df=5, size=N_DAYS)  # fat tails

returns = np.zeros(N_DAYS)
returns[0] = 0.0

# occasional regime shocks (stress periods) layered on top of GARCH vol
shock_days = np.random.choice(N_DAYS, size=8, replace=False)
shock_len = np.random.randint(15, 45, size=8)

stress_mask = np.zeros(N_DAYS, dtype=bool)
for d, l in zip(shock_days, shock_len):
    stress_mask[d: min(d + l, N_DAYS)] = True

# slow-moving drift regime (bull / sideways / bear) via a mean-reverting walk
drift_regime = np.zeros(N_DAYS)
drift_regime[0] = 0.0003
for t in range(1, N_DAYS):
    drift_regime[t] = 0.97 * drift_regime[t - 1] + np.random.normal(0, 0.00015)

MAX_SIGMA2 = 9e-4  # cap ~ (3% daily vol)^2, keeps the recursion numerically stable

for t in range(1, N_DAYS):
    stress_mult = 2.4 if stress_mask[t] else 1.0
    # base GARCH recursion driven by the *unstressed* shock so stress doesn't
    # feed back into itself and blow up the variance recursion
    base_shock = sigma2[t - 1] * min(eps[t - 1], 4.0) ** 2 if t > 0 else sigma2[t - 1]
    sigma2[t] = omega + alpha * base_shock + beta * sigma2[t - 1]
    sigma2[t] = min(sigma2[t], MAX_SIGMA2)
    vol = np.sqrt(sigma2[t]) * stress_mult
    shock = np.clip(eps[t], -4, 4)
    returns[t] = drift_regime[t] + vol * shock
    returns[t] = np.clip(returns[t], -0.12, 0.12)  # circuit-breaker-like cap

# ---- 2. Build price path from returns ----
close = START_PRICE * np.exp(np.cumsum(returns))

# ---- 3. Synthesize OHLC + volume around the close path ----
dates = pd.bdate_range(start=START_DATE, periods=N_DAYS)  # business days
open_ = np.empty(N_DAYS)
high = np.empty(N_DAYS)
low = np.empty(N_DAYS)

open_[0] = START_PRICE
for t in range(1, N_DAYS):
    gap = np.random.normal(0, 0.0015) * close[t - 1]
    open_[t] = close[t - 1] + gap

intraday_range = np.abs(np.random.normal(0, 1, N_DAYS)) * np.sqrt(sigma2) * close * 2.2 + close * 0.0015
high = np.maximum(open_, close) + intraday_range * np.random.uniform(0.2, 0.6, N_DAYS)
low = np.minimum(open_, close) - intraday_range * np.random.uniform(0.2, 0.6, N_DAYS)

base_volume = 1.8e7
volume = base_volume * (1 + 3.0 * (np.sqrt(sigma2) / np.sqrt(sigma2).mean() - 1).clip(-0.6, 3)) \
         * np.random.lognormal(mean=0, sigma=0.15, size=N_DAYS)
volume = volume.clip(min=3e6)

df = pd.DataFrame({
    "date": dates,
    "open": open_.round(2),
    "high": high.round(2),
    "low": low.round(2),
    "close": close.round(2),
    "volume": volume.round(0).astype(int),
})

df.to_csv("data/banknifty_daily.csv", index=False)
print(f"Wrote {len(df)} rows to data/banknifty_daily.csv")
print(df.tail())
