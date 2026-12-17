"""Cache public Binance USD-M archives, without account access."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import is_zipfile

import pandas as pd
import requests

from config.settings import MEASURED_FUTURES_BASKET

ROOT = Path("data/v2")
SYMBOLS = MEASURED_FUTURES_BASKET.split(",")


def fetch(item):
    symbol, month, kind = item
    interval = "1d" if kind == "klines" else kind
    filename = f"{symbol}-{interval}-{month}.zip"
    folder = f"{symbol}/1d" if kind == "klines" else symbol
    path = ROOT / symbol / kind / filename
    if is_zipfile(path):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://data.binance.vision/data/futures/um/monthly/{kind}/{folder}/{filename}"
    for _ in range(3):
        try:
            response = requests.get(url, timeout=20)
            response.raise_for_status()
            path.write_bytes(response.content)
            if is_zipfile(path):
                return
        except requests.RequestException:
            continue
    print("Missing", filename, flush=True)


if __name__ == "__main__":
    months = pd.period_range("2022-08", "2026-11", freq="M")
    with ThreadPoolExecutor(12) as pool:
        list(pool.map(fetch, ((s, m, k) for m in months for s in SYMBOLS
                              for k in ("klines", "fundingRate"))))
