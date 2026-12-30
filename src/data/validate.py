from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

REQUIRED_COLUMNS = ["date", "open", "high", "low", "close", "adj_close", "volume", "ticker"]
PRICE_COLUMNS = ["open", "high", "low", "close", "adj_close"]


def validate_dataframe(df: pd.DataFrame, ticker: str) -> dict:
    """Run core quality checks on one ticker's OHLCV DataFrame."""
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        return {
            "ticker": ticker,
            "status": "FAIL",
            "rows": len(df),
            "missing_cols": ",".join(missing_cols),
        }

    data = df.copy()
    data["date"] = pd.to_datetime(data["date"])
    is_sorted = data["date"].is_monotonic_increasing
    dup_dates = int(data["date"].duplicated().sum())

    null_count = int(data[PRICE_COLUMNS + ["volume"]].isna().sum().sum())
    bad_prices = int((data[PRICE_COLUMNS] <= 0).any(axis=1).sum())
    bad_ohlc = int(
        (
            (data["high"] < data["low"])
            | (data["high"] < data[["open", "close"]].max(axis=1))
            | (data["low"] > data[["open", "close"]].min(axis=1))
        ).sum()
    )
    neg_volume = int((data["volume"] < 0).sum())
    zero_volume = int((data["volume"] == 0).sum())

    date_gaps = data["date"].diff().dt.days
    large_gaps = int((date_gaps > 4).sum())

    daily_returns = data["adj_close"].pct_change().abs()
    extreme_jumps = int((daily_returns > 0.25).sum())

    has_error = dup_dates > 0 or not is_sorted or bad_prices > 0 or neg_volume > 0
    has_warn = any(
        [null_count > 0, bad_ohlc > 0, zero_volume > 0, large_gaps > 0, extreme_jumps > 0]
    )
    status = "FAIL" if has_error else ("WARN" if has_warn else "PASS")

    return {
        "ticker": ticker,
        "status": status,
        "rows": len(data),
        "start": data["date"].min().strftime("%Y-%m-%d"),
        "end": data["date"].max().strftime("%Y-%m-%d"),
        "nulls": null_count,
        "dups": dup_dates,
        "sorted": is_sorted,
        "bad_prices": bad_prices,
        "bad_ohlc": bad_ohlc,
        "zero_vol": zero_volume,
        "gaps>4d": large_gaps,
        "jumps>25%": extreme_jumps,
    }


def validate_all_raw(raw_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    """Validate every Parquet file in data/raw and return a summary DataFrame."""
    files = sorted(raw_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No .parquet files found in {raw_dir}")

    results = []
    for path in files:
        df = pd.read_parquet(path)
        ticker = df["ticker"].iloc[0] if "ticker" in df.columns and not df.empty else path.stem
        results.append(validate_dataframe(df, ticker=str(ticker)))

    return pd.DataFrame(results)


if __name__ == "__main__":
    summary = validate_all_raw()
    print(summary.to_string(index=False))

    if summary["rows"].nunique() > 1:
        print("\n[WARN] Tickers have different row counts — check date alignment.")
    else:
        print(f"\n[OK] All {len(summary)} tickers align on {summary['rows'].iloc[0]} rows.")
