# Code Walkthrough & Design Rationale (Phases 0–1)

This guide explains **what** every file built so far does, **why** each piece of code exists, and **what to say** if a professor or interviewer asks about your design choices.

---

## Table of Contents
1. [Project Config — `configs/project.yaml`](#1-project-config--configsprojectyaml)
2. [Tooling Config — `pyproject.toml` & `.env.example`](#2-tooling-config--pyprojecttoml--envexample)
3. [Data Ingestion — `src/data/ingest.py`](#3-data-ingestion--srcdataingestpy)
4. [Runner Script — `scripts/fetch_data.py`](#4-runner-script--scriptsfetch_datapy)
5. [Data Validation — `src/data/validate.py`](#5-data-validation--srcdatavalidatepy)
6. [EDA & Stationarity — `notebooks/01_eda.ipynb`](#6-eda--stationarity--notebooks01_edaipynb)
7. [Quick Viva / Interview Q&A](#7-quick-viva--interview-qa)

---

## 1. Project Config — `configs/project.yaml`

### What it does
Stores every project-level setting in one human-readable YAML file:
- Data source (`yfinance`), market (`US`), interval (`1d`), date range (`2016-01-01` → latest).
- Benchmark (`SPY`) and 6 sector-diverse tickers (`AAPL`, `MSFT`, `JPM`, `JNJ`, `PG`, `XOM`).
- Targets (`log_return`, `direction`), horizons (`1d`, `5d`, `20d`).
- Walk-forward validation windows, backtest fees/slippage, and baseline names.

### Why we use it
- **Single source of truth:** Instead of hardcoding tickers and dates across 10 scripts, notebooks, and API routes, everything reads from one file.
- **Easy experimentation:** Switching from US stocks to Indian NSE stocks (`TCS.NS`, `^NSEI`) or changing horizons only requires editing one file.
- **Reproducibility:** Professors and reviewers can immediately see every assumption in 40 lines.

---

## 2. Tooling Config — `pyproject.toml` & `.env.example`

### `pyproject.toml`
- **`[tool.ruff]`** enforces consistent line length (`100`), Python `3.12` syntax, and lint rules (`E` errors, `F` unused/undefined names, `I` import sorting, `UP` modern Python syntax, `B` common bug patterns).
- **`[tool.pytest.ini_options]`** sets `pythonpath = ["."]` and `testpaths = ["tests"]` so `pytest` can always find `src/` without path hacks.

**Why:** Clean formatting and automated checks signal production-level engineering on a resume.

### `.env.example`
- Lists the environment variable names (`APP_ENV`, `API_HOST`, `API_PORT`, `MLFLOW_TRACKING_URI`, `NEWS_API_KEY`) with safe placeholder values.

**Why:** Teammates/graders know what variables the app needs, while real secrets stay in `.env` (which is gitignored and never leaked to GitHub).

---

## 3. Data Ingestion — `src/data/ingest.py`

### Imports & Constants
```python
RAW_DATA_DIR = Path("data/raw")
DEFAULT_CONFIG_PATH = Path("configs/project.yaml")
```
- Uses `pathlib.Path` instead of raw strings so paths work cleanly on Windows, macOS, and Linux (no `\` vs `/` bugs).

### `load_config(config_path)`
```python
with open(config_path, encoding="utf-8") as f:
    return yaml.safe_load(f)
```
- **`yaml.safe_load`** parses YAML safely without allowing arbitrary Python object execution (unlike `yaml.load`).
- **`encoding="utf-8"`** prevents Windows encoding crashes on characters like em-dashes (`—`).

### `fetch_ticker(ticker, start_date, end_date, interval, force)`
Step-by-step breakdown:

1. **Create folder safely & sanitize filename:**
   ```python
   RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
   safe_name = ticker.replace("^", "IDX_")
   cache_path = RAW_DATA_DIR / f"{safe_name}.parquet"
   ```
   - `exist_ok=True` avoids errors when the folder already exists.
   - Index tickers like `^NSEI` contain `^`, which can behave awkwardly in filenames/shells, so we replace it.
   - **Why Parquet instead of CSV?** Parquet stores exact data types (dates stay dates, floats stay floats), compresses ~3–5× smaller, and loads much faster.

2. **Cache check:**
   ```python
   if cache_path.exists() and not force:
       return pd.read_parquet(cache_path)
   ```
   - **Why:** Downloading from Yahoo Finance on every run is slow, risks rate limits, and can give slightly different historical numbers on later days. Caching guarantees fast, repeatable experiments unless `--force` is passed.

3. **Download with `auto_adjust=False`:**
   ```python
   df = yf.download(..., auto_adjust=False, progress=False)
   ```
   - **Why `auto_adjust=False`?** Keeps both raw `Close` and split/dividend-adjusted `Adj Close`. We use `adj_close` for return calculations so stock splits and dividends don't look like fake crashes, while keeping raw `close` for display/inspection.
   - **Why `progress=False`?** Keeps console output clean when running in scripts or CI.

4. **Flatten MultiIndex columns:**
   ```python
   if isinstance(df.columns, pd.MultiIndex):
       df.columns = df.columns.get_level_values(0)
   ```
   - **Why:** Newer `yfinance` versions return nested two-level headers like `('Close', 'AAPL')` even for one ticker. Flattening to level 0 turns them into clean flat columns (`Close`, `Open`, etc.).

5. **Normalize, tag, sort, deduplicate:**
   ```python
   df = df.reset_index()
   df.columns = [str(col).strip().lower().replace(" ", "_") for col in df.columns]
   df["ticker"] = ticker
   df = df.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)
   ```
   - `reset_index()` turns `Date` from the index into a normal column so Parquet stores it consistently.
   - Lowercase snake_case names (`adj_close`, not `Adj Close`) prevent typo bugs downstream.
   - Adding `ticker` makes the file self-describing even if multiple DataFrames are concatenated later.
   - Sorting chronologically and dropping duplicate dates protects every rolling indicator and walk-forward split from scrambled time order.

### `fetch_all_tickers(config_path, force)`
- Combines `[benchmark] + basket symbols` from `project.yaml` and calls `fetch_ticker()` for each one.
- **Why:** Keeps batch orchestration separate from single-ticker logic so both stay easy to read, test, and reuse.

---

## 4. Runner Script — `scripts/fetch_data.py`

```python
sys.path.append(str(Path(__file__).resolve().parents[1]))
```
- **Why:** When you run `python scripts/fetch_data.py`, Python puts `scripts/` on the import path, not the project root—so `from src.data.ingest import ...` would otherwise fail. Adding `parents[1]` resolves that quickly. *(Longer-term upgrade: make `src` an editable package via `pip install -e .` and remove this line.)*

```python
force = "--force" in sys.argv
```
- Gives a simple CLI switch to refresh cached files without rewriting the script. *(Upgrade: switch to `argparse` later.)*

---

## 5. Data Validation — `src/data/validate.py`

### Why validate raw data at all?
"Garbage in, garbage out." Financial APIs occasionally return missing dates, zero volume, duplicate rows, negative prices, or unadjusted stock-split jumps. One corrupted tick can completely distort a model's loss and backtest.

### Project-Root Path Anchoring
```python
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
```
- Unlike relative `Path("data/raw")`, anchoring to `__file__` works no matter which directory you run the script from (root, `scripts/`, `notebooks/`, or CI).

### Every Check Inside `validate_dataframe()`
| Check | Code Logic | Why It Matters |
| :--- | :--- | :--- |
| **Schema check** | Compare `REQUIRED_COLUMNS` vs `df.columns` | Catches API format changes immediately before downstream crashes. |
| **Monotonic time order** | `data["date"].is_monotonic_increasing` | Rolling windows and lag features silently leak future data if dates are out of order. |
| **Duplicate dates** | `data["date"].duplicated().sum()` | Duplicate rows break lag alignment and double-count returns. |
| **Null count** | `data[PRICE_COLUMNS + ["volume"]].isna().sum().sum()` | Tells us whether imputation is needed (instead of silently hiding NaNs). |
| **Non-positive prices** | `(data[PRICE_COLUMNS] <= 0).any(axis=1).sum()` | Prices cannot be `0` or negative; `log(0)` produces `-inf`. |
| **OHLC consistency** | `high < low`, `high < max(open, close)`, `low > min(open, close)` | Mathematically impossible for a valid trading candle—indicates bad upstream data. |
| **Volume sanity** | `volume < 0` (error) and `volume == 0` (warn) | Negative volume is impossible; zero volume flags halts or placeholder holiday rows. |
| **Calendar gaps > 4 days** | `(data["date"].diff().dt.days > 4).sum()` | Normal weekends + 1 holiday are 3–4 days; larger gaps warn of missing downloads or halts. |
| **Extreme jumps > 25%** | `(data["adj_close"].pct_change().abs() > 0.25).sum()` | Spots unadjusted splits (e.g., 2-for-1 looking like a `-50%` crash) or corrupted ticks. |

### `FAIL` vs `WARN` vs `PASS`
- **`FAIL`:** Structurally invalid data that *must* be fixed before modeling (duplicates, unsorted dates, prices `<= 0`, negative volume).
- **`WARN`:** Suspicious rows worth inspecting manually (nulls, OHLC anomalies, zero volume, gaps > 4d, jumps > 25%).
- **`PASS`:** Clean dataset ready for EDA and feature engineering.

### Cross-Ticker Alignment Check
```python
if summary["rows"].nunique() > 1:
```
- All 7 US tickers should trade on the same market calendar. In your run, every ticker aligned cleanly on **2,763 rows (`2016-01-04` → `2026-12-29`)**.

---

## 6. EDA & Stationarity — `notebooks/01_eda.ipynb`

Each section answers a concrete modeling question:

### 1. Portable `RAW_DIR` Lookup
```python
RAW_DIR = Path("../data/raw")
if not RAW_DIR.exists():
    RAW_DIR = Path("data/raw")
```
- **Why:** Notebooks inside `notebooks/` usually run with `cwd = notebooks/`, so `../data/raw` works. Falling back to `data/raw` keeps it working if someone runs from project root.

### 2. Log Returns (`np.log(prices / prices.shift(1))`)
- **Why log returns instead of raw prices?**
  - Raw prices trend upward over time (non-stationary). Models trained on 2016–2020 prices struggle when 2026 prices sit in an unseen range.
  - Log returns are centered near `0`, **scale-free** (comparable across a $50 stock and a $500 stock), **time-additive** (a 5-day log return equals the sum of 5 daily log returns), and **symmetric** (`+10%` and `-10%` log moves cancel cleanly).

### 3. Normalized Price Plot (`prices / prices.iloc[0] * 100`)
- Scales every stock to start at `100` on `2016-01-04`.
- **Why:** Lets you compare relative growth across tickers with very different share prices on one chart.

### 4. Return Distribution Summary (Annualized Vol, Skew, Excess Kurtosis)
- `std * sqrt(252)` converts daily volatility to annualized volatility (there are ~252 US trading days per year; standard deviation scales with $\sqrt{T}$).
- **Excess kurtosis (`6.0` to `14.6` in your data)** measures **fat tails** compared to a normal distribution (`0.0`).
- **Why it matters:** Crash days happen far more often than a bell curve predicts, which justifies **empirical/quantile prediction intervals (`P10/P50/P90`)** instead of naive `mean ± 1.96 * std`.

### 5. Rolling 21-Day Volatility
- `21` trading days ≈ 1 calendar month.
- **Why:** Visualizes **volatility clustering** (calm periods vs. 2020 crash / 2022 drawdown), motivating volatility features and **regime-based error slicing** later.

### 6. Correlation Matrix
- Shows how closely daily returns move together.
- **Why:** Proves our basket genuinely spans diverse behaviors (`MSFT` `0.76` with `SPY` vs. `JNJ` `0.41` and `XOM` `0.47`) rather than testing 6 copies of the same stock.

### 7. ACF Plots: Raw Price vs. Log Return vs. `|Log Return|`
- **Confidence band `±1.96 / sqrt(N)`:** Under white noise, 95% of sample autocorrelations fall inside this band; bars outside it suggest real serial correlation.
- **What your real data showed:**
  - Raw price ACF(1) = **`0.9992 – 0.9997`** → random walk (explains why raw-price R² ≈ 0.999 is a trap!).
  - Log-return ACF(1) = **`-0.017 to -0.126`** → weak linear predictability (direction is noisy).
  - `|Log return|` ACF(1) = **`0.226 – 0.353`** → strong **volatility clustering** (magnitude is much more predictable than sign!).

### 8. Stationarity Tests (`adfuller` / `kpss` + Pure-NumPy Dickey-Fuller Fallback)
- Runs `statsmodels`' **ADF** (null: non-stationary) and **KPSS** (null: stationary) when available.
- **Why the fallback exists:** Windows Application Control blocked SciPy's `_distance_pybind` DLL on your machine, which prevents `statsmodels` from importing. The pure-NumPy Dickey-Fuller regression tests $\Delta y_t = \alpha + \gamma y_{t-1} + \varepsilon_t$ and computes the t-statistic for $\gamma = 0$:
  - Raw `adj_close`: `t = -0.89 to +0.57` (not below `-2.86` → **non-stationary**).
  - `log_return`: `t = -53.4 to -59.6` (far below `-2.86` → **stationary**).

---

## 7. Quick Viva / Interview Q&A

**Q: Why didn't you just predict tomorrow's closing price directly?**
> Raw prices are non-stationary (ACF(1) ≈ `0.999`, DF `t > -0.9`). A trivial model copying yesterday's price scores R² ≈ `0.99`, hiding poor predictive power. Predicting stationary **log returns** (`DF t < -53`) forces the model to beat the naive `return = 0` baseline honestly.

**Q: Why use `adj_close` instead of `close` for returns?**
> `adj_close` adjusts for stock splits and dividends, preventing artificial jumps from corrupting features, targets, and backtests.

**Q: Why validate OHLC logic and calendar alignment before EDA?**
> Silent data errors (duplicate dates, bad ticks, unsorted rows) cause look-ahead bias or fake extreme returns. Automated validation makes the pipeline fail fast and visibly.

**Q: Why keep ML logic in `src/` instead of putting everything inside notebooks?**
> Notebooks are great for exploration and charts, while modular code in `src/` is reusable by training scripts, unit tests, and the FastAPI backend without copy-pasting.

**Q: What did your EDA actually change about your modeling plan?**
> Three concrete decisions: (1) predict **log returns** (stationarity), (2) include **volatility features** (`|return|` ACF(1) = `0.23–0.35`), and (3) output **quantile/empirical intervals** instead of Gaussian bands (excess kurtosis `6.0–14.6`).
