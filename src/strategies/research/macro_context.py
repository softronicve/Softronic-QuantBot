"""Descriptive weekly correlations, isolated from the paper execution rules."""
import pandas as pd
import requests

from src.strategies.research.compare_v2 import dataset
from src.strategies.research.v2_data import ROOT


def report():
    frames = dataset(early=True)
    prices = pd.DataFrame({s: f.close for s, f in frames.items()})
    weekly = prices.resample("W-FRI").last().pct_change(fill_method=None)
    weekly = weekly.loc["2021-05-07":"2026-11-27"]
    returns = {"BTC": weekly.BTCUSDT, "equal_weight_12": weekly.mean(axis=1)}
    rows = []
    for code in ("NASDAQCOM", "DGS2", "DTWEXBGS", "VIXCLS"):
        path = ROOT / f"{code}.csv"
        if not path.exists():
            response = requests.get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={code}", timeout=40)
            response.raise_for_status()
            path.write_bytes(response.content)
        series = pd.read_csv(path, index_col=0, parse_dates=True)[code].resample("W-FRI").last()
        change = series.diff() if code in ("DGS2", "VIXCLS") else series.pct_change(fill_method=None)
        for asset, values in returns.items():
            paired = pd.concat([values, change], axis=1, join="inner").dropna()
            rows.append(dict(asset=asset, indicator=code, weeks=len(paired),
                             concurrent=values.corr(change), following=values.shift(-1).corr(change)))
    result = pd.DataFrame(rows)
    result.to_csv(ROOT / "macro.csv", index=False)
    print(result.round(3).to_string(index=False))


if __name__ == "__main__":
    report()
