"""Cache public Binance USD-M archives, without account access."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import is_zipfile

import pandas as pd
import requests

from config.settings import MEASURED_FUTURES_BASKET

ROOT = Path("data/v2")
SYMBOLS = MEASURED_FUTURES_BASKET.split(",")


def fetch(item, root=ROOT):
    symbol, month, kind = item
    interval = "1d" if kind == "klines" else kind
    filename = f"{symbol}-{interval}-{month}.zip"
    folder = f"{symbol}/1d" if kind == "klines" else symbol
    path = root / symbol / kind / filename
    if is_zipfile(path):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    cadence = "daily" if len(str(month)) == 10 else "monthly"
    url = f"https://data.binance.vision/data/futures/um/{cadence}/{kind}/{folder}/{filename}"
    for _ in range(3):
        try:
            response = requests.get(url, timeout=20)
            response.raise_for_status()
            path.write_bytes(response.content)
            if is_zipfile(path):
                return
        except requests.RequestException:
            continue
    raise OSError(f"Missing or invalid archive: {filename}")


def fill_gaps():
    missing = ["2022-02-26", "2022-02-27", "2022-02-28", "2022-04-01", "2022-04-02"]
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(lambda item: fetch(item, ROOT / "holdout"),
                      ((s, day, "klines") for s in ("SOLUSDT", "XRPUSDT", "LTCUSDT", "TRXUSDT")
                       for day in missing)))


def download_baseline():
    months = pd.period_range("2022-08", "2026-11", freq="M")
    with ThreadPoolExecutor(12) as pool:
        list(pool.map(fetch, ((s, m, k) for m in months for s in SYMBOLS
                              for k in ("klines", "fundingRate"))))


if __name__ == "__main__":
    download_baseline()
    fill_gaps()
    with ThreadPoolExecutor(12) as pool:
        first = pd.period_range("2021-01", "2021-07", freq="M")
        list(pool.map(lambda item: fetch(item, ROOT / "early"),
                      ((s, m, k) for m in first for s in SYMBOLS for k in ("klines", "fundingRate"))))
        earlier = pd.period_range("2021-08", "2022-07", freq="M")
        list(pool.map(lambda item: fetch(item, ROOT / "holdout"),
                      ((s, m, k) for m in earlier for s in SYMBOLS for k in ("klines", "fundingRate"))))
