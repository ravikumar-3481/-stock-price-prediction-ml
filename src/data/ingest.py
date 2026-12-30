from pathlib import Path

import pandas as pd
import yaml
import yfinance as yf

RAW_DATA_DIR = Path("data/raw")
DEFAULT_CONFIG_PATH = Path("configs/project.yaml")


def load_config(config_path: Path = DEFAULT_CONFIG_PATH) -> dict:
    """Load project settings from YAML config."""
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def fetch_ticker(
    ticker: str,
    start_date: str,
    end_date: str | None = None,
    interval: str = "1d",
    force: bool = False,
) -> pd.DataFrame:
    """Download OHLCV data for one ticker and cache it as Parquet."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = ticker.replace("^", "IDX_")
    cache_path = RAW_DATA_DIR / f"{safe_name}.parquet"

    if cache_path.exists() and not force:
        print(f"[CACHE] Loading {ticker} from {cache_path}")
        return pd.read_parquet(cache_path)

    print(f"[FETCH] Downloading {ticker} ({start_date} -> {end_date or 'latest'})...")
    df = yf.download(
        ticker,
        start=start_date,
        end=end_date,
        interval=interval,
        auto_adjust=False,
        progress=False,
    )

    if df.empty:
        print(f"[WARN] No data returned for {ticker}")
        return df

    # Flatten MultiIndex columns returned by newer yfinance versions
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.reset_index()
    df.columns = [str(col).strip().lower().replace(" ", "_") for col in df.columns]
    df["ticker"] = ticker
    df = df.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)

    df.to_parquet(cache_path, index=False)
    print(f"[SAVED] {ticker}: {len(df)} rows -> {cache_path}")
    return df


def fetch_all_tickers(
    config_path: Path = DEFAULT_CONFIG_PATH,
    force: bool = False,
) -> dict[str, pd.DataFrame]:
    """Fetch benchmark and all basket tickers defined in project.yaml."""
    config = load_config(config_path)
    data_cfg = config["data"]
    tickers = [config["tickers"]["benchmark"]] + [
        item["symbol"] for item in config["tickers"]["basket"]
    ]

    results: dict[str, pd.DataFrame] = {}
    for ticker in tickers:
        results[ticker] = fetch_ticker(
            ticker=ticker,
            start_date=data_cfg["start_date"],
            end_date=data_cfg["end_date"],
            interval=data_cfg["interval"],
            force=force,
        )
    return results
