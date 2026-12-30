# Feature Engineering Walkthrough — `src/features/build_features.py`

This guide explains [build_features.py](file:///D:/projects/stock-price-prediction-ml/src/features/build_features.py) in simple terms: **how the code is structured**, **what every feature group means**, and **why each design choice matters** for ML rigor and your university viva.

---

## 1. Big Picture (In 3 Sentences)
Raw stock prices (`open`, `high`, `low`, `close`, `volume`) are hard for ML models to learn from directly because prices drift upward over time and differ wildly between stocks.  
This script converts each raw ticker file (`2,763` rows) into **31 scale-free, past-only features** (clues known *today*) and **6 future targets** (what happens *1, 5, or 20 trading days later*).  
The result (`2,703` rows per ticker) is saved cleanly in `data/features/<TICKER>.parquet`, ready for walk-forward training and live inference.

```text
data/raw/AAPL.parquet  (2,763 rows)
        │
        ├──► Past-only features  (31 cols — look backward ONLY)
        ├──► Future targets      (6 cols  — ONLY columns using shift(-h))
        │
        ├──► Drop first 60 warm-up rows (leading NaNs from 60-day rolling windows)
        └──► Keep last 20 rows (targets are NA, features are valid for live prediction!)
        │
data/features/AAPL.parquet (2,703 rows)
```

---

## 2. File Structure (What Each Function Does)

| Function | Simple Purpose | Why It's Separate |
| :--- | :--- | :--- |
| `load_horizons()` | Reads `[1, 5, 20]` from `configs/project.yaml`. | Single source of truth — changing horizons in YAML updates everything automatically. |
| `compute_rsi()` | Calculates Wilder's 14-day RSI (`0`–`100`). | Keeps multi-step indicator math isolated, readable, and easy to unit test. |
| `build_features()` | Core pipeline for **one** ticker DataFrame: computes features, targets, and cleans warm-up rows. | Pure function (no disk I/O), so unit tests and FastAPI can reuse it directly. |
| `get_feature_columns()` | Returns only the 31 safe feature names (excludes dates, raw prices, and `target_*`). | Prevents accidentally feeding future targets or raw prices into `X`. |
| `get_target_columns()` | Returns only columns starting with `target_`. | Makes training loops clean and consistent across horizons. |
| `build_all_features()` | Loops over every file in `data/raw/`, runs `build_features()`, and saves to `data/features/`. | Separates batch disk I/O from feature math. |

---

## 3. Why Every Feature Group Exists

### A. Returns & Momentum (`log_ret_1d`, `ret_lag_1..20`, `mom_5d/10d/20d`)
- **What it measures:** Today's percentage move, previous days' moves, and short/medium-term trends (1 week, 2 weeks, 1 month).
- **Why we use it:** Raw prices are non-stationary (`ACF(1) ≈ 0.999` from our EDA). Log returns are stationary, centered near `0`, and time-additive — so models can compare a `$25` stock in 2016 with a `$250` stock in 2026 on the same scale.

### B. Moving Average Ratios (`close_to_sma_10/20/50`, `close_to_ema_12/26`, `sma_10_to_50`)
- **What it measures:** How far the price is above or below its recent average, and whether short-term trend is above long-term trend.
- **Why ratios (`close / sma - 1`) instead of raw `sma`?** A raw 50-day average is `$30` in 2016 and `$250` in 2026. Subtracting `1` turns it into a **percentage distance** (e.g., `+0.04` = `4%` above average), which stays comparable across time and across stocks.

### C. Volatility (`vol_5d/20d/60d`, `atr_14_pct`)
- **What it measures:** How wildly the price is moving (rolling return standard deviation + Average True Range divided by `close`).
- **Why we use it:** Our EDA proved strong **volatility clustering** (`|return|` autocorrelation = `0.23–0.35`). Even when direction is noisy, volatility regimes are much more predictable — crucial for both risk modeling and uncertainty bands.

### D. Oscillators & Bands (`rsi_14`, `macd_pct`, `macd_signal_pct`, `macd_hist_pct`, `bb_pct_b`, `bb_width`)
- **What it measures:**
  - `rsi_14` (0–100): measures overbought/oversold momentum using Wilder's causal exponential smoothing.
  - `macd_pct`: difference between fast (12d) and slow (26d) EMA **divided by `close`** so it's scale-free.
  - `bb_pct_b`: where price sits inside its 20-day Bollinger Bands (`0` = lower band, `1` = upper band).
  - `bb_width`: how wide the bands are (volatility squeeze vs. breakout).
- **Why we use them:** Classic domain signals capturing mean-reversion vs. breakout tension without importing fragile C-binary libraries (`TA-Lib`).

### E. Intraday Range & Volume (`hl_spread_pct`, `oc_return`, `volume_zscore_20`)
- **What it measures:**
  - `hl_spread_pct`: intraday high-low swing relative to price.
  - `oc_return`: open-to-close conviction within the day.
  - `volume_zscore_20`: whether today's volume is unusually high/low compared to the **past 20 days only** (using `log1p(volume)` to tame huge volume spikes).
- **Why rolling z-score instead of full-dataset z-score?** A full-dataset z-score uses future years' mean and std — which is **data leakage**. Rolling 20-day z-score only sees data up to today.

### F. Calendar (`day_of_week`, `month`)
- **What it measures:** Monday-to-Friday (`0`–`4`) using `dt.day_of_week` (avoids pandas' deprecation warning) and month (`1`–`12`).
- **Why we use it:** Captures mild calendar effects (e.g., Monday/Friday patterns or end-of-quarter rebalancing).

---

## 4. Target Variables & The Golden Rule (No Leakage!)

```python
out[target_col] = np.log(close.shift(-h) / close)
out[dir_col] = pd.Series(
    np.where(out[target_col].isna(), pd.NA, (out[target_col] > 0).astype("int64")),
    index=out.index,
    dtype="Int64",
)
```

- **The Golden Rule:** **Only** columns starting with `target_` are allowed to call `.shift(-h)` (peek into the future). Every feature column only looks at row `t` and earlier.
- **Why nullable `Int64` for `target_dir`?** Without it, pandas converts missing future rows into `False` → `0`, which falsely labels *unknown future days* as "down days"! Using `Int64` keeps unknown rows safely as `<NA>`.
- **Why we drop leading NaNs but keep trailing NaNs:**
  - The first **60 rows** don't have enough history to compute `vol_60d`, so they are dropped (`2,763 − 60 = 2,703`). We **never** backfill (`bfill()`), because that would copy future values backward.
  - The last **1–20 rows** have complete features, just no known future return yet — keeping them means we can immediately feed the newest row into our web app for **live forecasting**!

### Real Alignment Check (Verified on Your `AAPL` Data)
| Date | `log_ret_1d` (Known Today) | `target_log_ret_1d` (Next Day) | `target_dir_1d` |
| :--- | :---: | :---: | :---: |
| `2026-12-24` | `+0.009417` | `-0.005541` *(matches 12-28!)* | `0` |
| `2026-12-28` | `-0.005541` | `-0.001048` *(matches 12-29!)* | `0` |
| `2026-12-29` | `-0.001048` | `NaN` *(future not known yet)* | `<NA>` |

---

## 5. Quick Viva / Interview Q&A

**Q: Why did you normalize MACD and ATR by price?**
> Without dividing by price, a `$5` move looks tiny on a `$500` stock and huge on a `$20` stock. Dividing makes every indicator scale-free across both time and tickers.

**Q: Why keep `raw_close` / `adj_close` in the Parquet file if they aren't model features?**
> We need them for plotting charts, reconstructing predicted prices from predicted log returns, and running backtests — while `get_feature_columns()` guarantees they stay out of `X`.

**Q: How do you prove none of your features leak future data?**
> First, every feature strictly uses causal operations (`shift(+k)`, rolling windows, causal `ewm`). Second, in **Task 14**, we'll write an automated `pytest` test that modifies future prices and asserts past feature rows do **not** change!
