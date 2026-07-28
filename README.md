# Bank Nifty — Equity Index Behaviour Model

Baseline directional-probability and volatility-regime research on Bank Nifty
daily data, with a working dashboard frontend.

- Rolling-window feature engineering (volatility, momentum, oscillators)
- Volatility-regime classification (Low / Medium / High) via expanding quantiles
- Walk-forward directional models (Logistic Regression + Random Forest) —
  every prediction shown is genuinely out-of-sample
- A static dashboard (`frontend/index.html`) that visualizes all of it

**This is an educational research scaffold, not a trading system.** Baseline
accuracy on the bundled data hovers close to a coin flip, which is the honest
result for next-day direction on an index — see *Interpreting the results*
below.

## Project structure

```
banknifty-model/
├── data/
│   ├── generate_data.py       # generates a synthetic Bank Nifty-like OHLCV series
│   └── banknifty_daily.csv    # the daily dataset (swap this for real data)
├── src/
│   ├── features.py            # rolling-window feature engineering
│   ├── regime.py              # volatility regime classification
│   ├── model.py                # walk-forward LR + RF directional models
│   └── pipeline.py             # orchestrates the full run -> frontend/data.js
├── frontend/
│   ├── index.html              # dashboard (open directly in a browser)
│   ├── app.js                  # chart rendering (Chart.js, no build step)
│   └── data.js                 # generated JSON payload (do not hand-edit)
├── requirements.txt
└── README.md
```

## Quick start

```bash
pip install -r requirements.txt

# 1. (Optional) regenerate the synthetic dataset
python data/generate_data.py

# 2. Run the full pipeline: features -> regimes -> models -> dashboard data
python -m src.pipeline

# 3. Open the dashboard
#    just double-click frontend/index.html, or serve it locally:
cd frontend && python -m http.server 8000
# then visit http://localhost:8000
```

Every time you re-run `python -m src.pipeline`, `frontend/data.js` is
regenerated and the dashboard reflects the new numbers on next reload.

## Using real Bank Nifty data instead of the synthetic sample

This environment has no network access to exchange/market data feeds, so
`data/generate_data.py` simulates a series that reproduces the statistical
fingerprints real index data has (volatility clustering, regime shifts,
fat-tailed returns) — it is **not** real Bank Nifty history.

To use the real thing:

1. Download daily Bank Nifty OHLCV data (e.g. from NSE, an exchange data
   vendor, or your broker's historical data export).
2. Save it as `data/banknifty_daily.csv` with columns:
   `date, open, high, low, close, volume` (date as `YYYY-MM-DD`).
3. Re-run `python -m src.pipeline`. Nothing else needs to change — the
   feature engineering, regime classification, and models all operate on
   that schema.

## Methodology

**Features** (`src/features.py`) are computed causally — every value at row
`t` only uses information available up to and including day `t`, so nothing
downstream leaks future data into a prediction:
- Rolling realized volatility (10/20/50-day, annualized)
- Momentum / rate-of-change (5/10/20-day)
- Distance from 20/50/200-day moving averages, MA crossover flag
- RSI(14), MACD histogram, Bollinger %B(20,2)
- Volume z-score and 20-day volume trend
- 14-day Average True Range (as % of price)

**Volatility regimes** (`src/regime.py`) classify each day's 20-day
annualized volatility into Low / Medium / High using **expanding-window**
33rd/66th percentiles (not fixed, full-sample percentiles) — so the regime
label for day `t` never uses information from after day `t`. The dashboard's
regime ribbon and the regime-persistence table (average run length,
next-regime transition probabilities) are built from this.

**Directional models** (`src/model.py`) predict whether tomorrow's close is
higher than today's. Both models are evaluated **walk-forward**: starting
after an initial 500-day training window, the model is retrained every ~20
trading days on an expanding window and only ever predicts days it hasn't
seen. This is stricter than a single train/test split and avoids the
optimistic bias you get from k-fold cross-validation on time series.

- **Logistic Regression** — a linear, interpretable baseline
- **Random Forest** (300 trees, depth 4, min 20 samples/leaf) — captures
  non-linear feature interactions; also used for the feature-importance
  ranking shown on the dashboard

## Interpreting the results

Next-day direction on a liquid index is close to a random walk, so:
- Accuracy near 50% is the *expected*, honest baseline — not a bug.
- A small, consistent edge (e.g. 52-55% accuracy, ROC AUC modestly above
  0.5) is what a real baseline signal looks like; anything dramatically
  higher on this kind of task usually indicates leakage.
- The value of this project is the **scaffold**: reproducible walk-forward
  evaluation, leakage-safe regime labeling, and a dashboard to inspect where
  and when the model is (or isn't) doing better than chance — not a
  ready-to-trade signal.

## Extending this project

- Swap in real data (see above) and compare regime/behavior across actual
  market stress periods.
- Add features: options-implied volatility (India VIX), FII/DII flows,
  sector breadth, global index correlations.
- Add models: gradient boosting (XGBoost/LightGBM), a GARCH volatility
  forecast alongside the regime classifier, or a multi-day horizon target.
- Extend `src/pipeline.py`'s JSON payload and `frontend/app.js` to surface
  whatever new fields you add — the frontend has no build step, it just
  reads `data.js`.

## Disclaimer

This project is for educational and research purposes. It does not
constitute investment advice, and nothing here should be relied upon to
make trading or investment decisions.
