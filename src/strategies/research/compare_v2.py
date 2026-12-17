"""Replay each strategy on the same closed bars. Optional local DRY_RUN panel extension."""
import argparse
import json
import time
from datetime import datetime, timezone
from urllib.request import urlopen

import pandas as pd
from src.atomic_file import write_atomically

from src.strategies.quant_v2 import features, simulate
from src.strategies.research.basket_backtest import read_daily, summary
from src.strategies.research.v2_data import ROOT, SYMBOLS


def dataset(panel=False):
    snapshot = None
    if panel:
        with urlopen("http://127.0.0.1:8770/api/snapshot", timeout=20) as response:
            snapshot = json.load(response)
        report = snapshot["report"]
        if report["mode"] != "DRY_RUN" or report["status"] != "COMPLETED":
            raise ValueError("Expected a completed DRY_RUN report")
    frames = {}
    for symbol in SYMBOLS:
        folder = ROOT / symbol
        bars = read_daily((folder / "klines").glob("*.zip"))
        bars.index = pd.to_datetime(bars.day, unit="D")
        rates = pd.concat([pd.read_csv(p) for p in sorted((folder / "fundingRate").glob("*.zip"))])
        days = pd.to_datetime(rates.calc_time, unit="ms").dt.normalize()
        if rates.calc_time.duplicated().any() or rates.last_funding_rate.isna().any():
            raise ValueError(f"Invalid funding data for {symbol}")
        bars["funding"] = rates.groupby(days).last_funding_rate.sum()
        if bars.index.max() != pd.Timestamp("2026-11-30"):
            raise ValueError(f"Missing archive for {symbol}")
        if snapshot:
            source = snapshot["market"][symbol]
            recent = pd.DataFrame({k: source[k] for k in ("open", "high", "low", "close")},
                                  index=pd.to_datetime(source["time"], unit="s"))
            last = pd.Timestamp(report["cycle_date"]) - pd.Timedelta(days=1)
            cache = folder / "panel.csv"
            if cache.exists():
                recent = pd.concat([pd.read_csv(cache, index_col=0, parse_dates=True), recent])
                recent = recent.loc[~recent.index.duplicated(keep="last")].sort_index()
            recent = recent.loc[(recent.index > bars.index.max()) & (recent.index <= last)]
            if not recent.empty:
                bars = pd.concat([bars, recent.assign(funding=0.)])
            if bars.index.max() != last:
                raise ValueError(f"Panel data incomplete for {symbol}")
            if not recent.empty and recent.index.equals(pd.date_range("2026-12-01", last)):
                write_atomically(cache, recent.to_csv(lineterminator="\n"))
        frames[symbol] = features(bars)
    return frames


def compare(panel=False, cost=.003):
    frames = dataset(panel)
    end = frames["BTCUSDT"].index.max()
    output = ROOT / ("paper" if panel else "comparison")
    output.mkdir(exist_ok=True)
    comparisons = []
    for adaptive in (False, True):
        label = "v2" if adaptive else "v1"
        curve, trades, audit, book = simulate(frames, "2024-01-01", end, adaptive, cost)
        curve.to_csv(output / f"{label}-equity.csv", header=["equity"])
        trades.to_csv(output / f"{label}-trades.csv", index=False)
        audit.to_csv(output / f"{label}-audit.csv", index=False)
        (output / f"{label}-positions.json").write_text(json.dumps(book, default=str))
        print(label, end, summary(curve), len(trades), "closed", len(book), "open")
        print(trades.groupby(["style", "side"]).pnl.agg(["count", "sum"]))
        for year in (2024, 2025, 2026):
            fold = curve.loc[f"{year-1}-12-31":f"{year}-12-31"]
            print(year, summary(fold)["max_drawdown"])
            independent, closed, _, active = simulate(
                frames, f"{year}-01-01", fold.index[-1], adaptive, cost)
            stats = summary(independent)
            comparisons.append(dict(strategy=label, year=year, closed=len(closed), open=len(active),
                                    final=stats["final"], drawdown=stats["max_drawdown"],
                                    sharpe=stats["sharpe"]))
        print("Since Oct 26", curve.iloc[-1] / curve.loc["2026-10-25"] - 1)
    write_atomically(output / "walk-forward.csv", pd.DataFrame(comparisons).to_csv(index=False, lineterminator="\n"))
    print("DRY_RUN", output)
    return end


def watch():
    """Refresh the independent paper ledger once each completed UTC day."""
    last = None
    while True:
        expected = datetime.now(timezone.utc).date() - pd.Timedelta(days=1)
        if last != expected:
            try:
                last = compare(panel=True).date()
            except (OSError, ValueError, KeyError) as error:
                print("Panel unavailable or incomplete, retrying in 15 minutes", error, flush=True)
        time.sleep(900)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", action="store_true", help="Append closed panel bars with zero estimated funding")
    parser.add_argument("--watch", action="store_true", help="Refresh from local DRY_RUN panel daily")
    args = parser.parse_args()
    if args.watch:
        watch()
    else:
        compare(args.panel)
