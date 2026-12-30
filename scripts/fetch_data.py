import sys
from pathlib import Path

# Allow running directly as: python scripts/fetch_data.py
sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.data.ingest import fetch_all_tickers


def main() -> None:
    force = "--force" in sys.argv
    data = fetch_all_tickers(force=force)
    print(f"\nDone! Loaded {len(data)} tickers.")


if __name__ == "__main__":
    main()
