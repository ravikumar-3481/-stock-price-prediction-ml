from pathlib import Path

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
FEATURES_DATA_DIR = PROJECT_ROOT / "data" / "features"
CONFIG_PATH = PROJECT_ROOT / "configs" / "project.yaml"

META_COLUMNS = {"date", "ticker", "open", "high", "low", "close", "adj_close", "volume"}


def load_horizons(config_path: Path = CONFIG_PATH) -> list[int]:
    """Read forecast horizons (in trading days) from project.yaml."""
    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return [int(h) for h in config["targets"]["horizons_days"]]


def compute_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Compute causal Wilder-style RSI (0 to 100)."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    avg_gain = gain.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def build_features(df: pd.DataFrame, horizons: list[int] | None = None) -> pd.DataFrame:
    """Create past-only technical features and future log-return/direction targets."""
    if horizons is None:
        horizons = [1, 5, 20]

    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    out = out.sort_values("date").reset_index(drop=True)

    close = out["adj_close"]
    raw_close = out["close"]
    high = out["high"]
    low = out["low"]
    open_ = out["open"]
    volume = out["volume"]

    # --- Returns & momentum (strictly causal) ---
    out["log_ret_1d"] = np.log(close / close.shift(1))
    for lag in (1, 2, 3, 5, 10, 20):
        out[f"ret_lag_{lag}"] = out["log_ret_1d"].shift(lag)

    for window in (5, 10, 20):
        out[f"mom_{window}d"] = np.log(close / close.shift(window))

    # --- Moving average ratios (scale-free) ---
    sma_10 = close.rolling(10).mean()
    sma_20 = close.rolling(20).mean()
    sma_50 = close.rolling(50).mean()
    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()

    out["close_to_sma_10"] = close / sma_10 - 1.0
    out["close_to_sma_20"] = close / sma_20 - 1.0
    out["close_to_sma_50"] = close / sma_50 - 1.0
    out["close_to_ema_12"] = close / ema_12 - 1.0
    out["close_to_ema_26"] = close / ema_26 - 1.0
    out["sma_10_to_50"] = sma_10 / sma_50 - 1.0

    # --- Volatility (predictable clustering found in EDA) ---
    for window in (5, 20, 60):
        out[f"vol_{window}d"] = out["log_ret_1d"].rolling(window).std()

    prev_close = raw_close.shift(1)
    true_range = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["atr_14_pct"] = true_range.rolling(14).mean() / raw_close

    # --- Oscillators & bands (scale-free) ---
    out["rsi_14"] = compute_rsi(close, window=14)

    macd = ema_12 - ema_26
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    out["macd_pct"] = macd / close
    out["macd_signal_pct"] = macd_signal / close
    out["macd_hist_pct"] = (macd - macd_signal) / close

    bb_std = close.rolling(20).std()
    bb_upper = sma_20 + 2.0 * bb_std
    bb_lower = sma_20 - 2.0 * bb_std
    out["bb_pct_b"] = (close - bb_lower) / (bb_upper - bb_lower).replace(0.0, np.nan)
    out["bb_width"] = (bb_upper - bb_lower) / sma_20

    # --- Intraday range & volume (rolling z-score = zero leakage) ---
    out["hl_spread_pct"] = (high - low) / raw_close
    out["oc_return"] = (raw_close - open_) / open_

    log_vol = np.log1p(volume.clip(lower=0.0))
    vol_mean = log_vol.rolling(20).mean()
    vol_std = log_vol.rolling(20).std().replace(0.0, np.nan)
    out["volume_zscore_20"] = (log_vol - vol_mean) / vol_std

    # --- Calendar features ---
    out["day_of_week"] = out["date"].dt.day_of_week
    out["month"] = out["date"].dt.month

    # --- Future targets (ONLY columns using shift(-h)) ---
    for h in horizons:
        target_col = f"target_log_ret_{h}d"
        dir_col = f"target_dir_{h}d"
        out[target_col] = np.log(close.shift(-h) / close)
        out[dir_col] = pd.Series(
            np.where(out[target_col].isna(), pd.NA, (out[target_col] > 0).astype("int64")),
            index=out.index,
            dtype="Int64",
        )

    # Drop leading warm-up rows where past features are NaN.
    # Keep trailing rows (where target_* is NaN) so latest rows can be scored for inference.
    feature_cols = get_feature_columns(out)
    out = out.dropna(subset=feature_cols).reset_index(drop=True)
    return out


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return engineered past-only feature column names."""
    return [c for c in df.columns if c not in META_COLUMNS and not c.startswith("target_")]


def get_target_columns(df: pd.DataFrame) -> list[str]:
    """Return future target column names."""
    return [c for c in df.columns if c.startswith("target_")]


def build_all_features(
    raw_dir: Path = RAW_DATA_DIR,
    out_dir: Path = FEATURES_DATA_DIR,
    config_path: Path = CONFIG_PATH,
) -> dict[str, pd.DataFrame]:
    """Build and save feature Parquet files for every raw ticker."""
    horizons = load_horizons(config_path)
    files = sorted(raw_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No raw Parquet files found in {raw_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, pd.DataFrame] = {}

    for path in files:
        raw_df = pd.read_parquet(path)
        feat_df = build_features(raw_df, horizons=horizons)
        save_path = out_dir / path.name
        feat_df.to_parquet(save_path, index=False)
        results[path.stem] = feat_df
        print(
            f"[FEATURES] {path.stem:5s}: {len(feat_df)} rows, "
            f"{len(get_feature_columns(feat_df))} features, "
            f"{len(get_target_columns(feat_df))} targets -> {save_path.name}"
        )

    return results


if __name__ == "__main__":
    build_all_features()
