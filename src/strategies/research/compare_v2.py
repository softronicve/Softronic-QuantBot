"""Replay each strategy on the same closed bars. Optional local DRY_RUN panel extension."""
import argparse
import json
import time
from datetime import datetime, timezone
from urllib.request import urlopen

import pandas as pd
from config.settings import get_settings
from src.atomic_file import write_atomically
from src.engine.notifier import build_notifier

from src.strategies.quant_v2 import features, simulate
from src.strategies.research.basket_backtest import read_daily, summary
from src.strategies.research.v2_data import ROOT, SYMBOLS, download_baseline


def dataset(panel=False, *, holdout=False, early=False):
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
        folders = [folder]
        if holdout or early:
            folders.append(ROOT / "holdout" / symbol)
        if early:
            folders.append(ROOT / "early" / symbol)
        bars = read_daily(p for f in folders for p in (f / "klines").glob("*.zip"))
        bars.index = pd.to_datetime(bars.day, unit="D")
        rates = pd.concat([pd.read_csv(p) for f in folders for p in sorted((f / "fundingRate").glob("*.zip"))])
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
    for label, options in VERSIONS.items():
        curve, trades, audit, book = simulate(frames, "2024-01-01", end, cost=cost, **options)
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
                frames, f"{year}-01-01", fold.index[-1], cost=cost, **options)
            stats = summary(independent)
            comparisons.append(dict(strategy=label, year=year, closed=len(closed), open=len(active),
                                    final=stats["final"], drawdown=stats["max_drawdown"],
                                    sharpe=stats["sharpe"]))
        print("Since Oct 26", curve.iloc[-1] / curve.loc["2026-10-25"] - 1)
    write_atomically(output / "walk-forward.csv", pd.DataFrame(comparisons).to_csv(index=False, lineterminator="\n"))
    if panel:
        evaluate(frames, "2026-12-18", end, "forward", cost)
    else:
        historical = dataset(holdout=True)
        evaluate(historical, "2022-01-01", "2023-12-31", "holdout-results", cost)
        evaluate(historical, "2022-01-01", "2023-12-31", "stress-results", cost * 2)
        evaluate(frames, "2024-01-01", end, "reference-results", cost)
        early = dataset(early=True)
        evaluate(early, "2021-05-01", "2021-12-31", "v22-holdout", cost)
        evaluate(early, "2021-05-01", "2021-12-31", "v22-stress", cost * 2)
    print("DRY_RUN", output)
    return end


VERSIONS = {
    "v1": dict(adaptive=False),
    "v2": dict(adaptive=True),
    "v2.1": dict(adaptive=True, filtered=True),
    "v2.2": dict(adaptive=True, filtered=True, preserve=True),
    "long025": dict(adaptive=True, long_budget=.25),
    "long050": dict(adaptive=True, long_budget=.5),
}


def evaluate(frames, start, end, name, cost):
    destination = ROOT / name
    destination.mkdir(exist_ok=True)
    results = []
    details = {}
    for label, options in VERSIONS.items():
        if pd.Timestamp(end) < pd.Timestamp(start):
            results.append(dict(version=label, start=start, equity=10000, status="waiting", mode="DRY_RUN"))
            continue
        curve, trades, audit, book = simulate(frames, start, end, cost=cost, **options)
        stats = summary(curve)
        if name == "forward":
            positions = []
            for symbol, (side, qty, entry, stop, style, opened, carried) in book.items():
                mark = float(frames[symbol].loc[curve.index[-1], "close"])
                positions.append(dict(symbol=symbol, side=side, quantity=qty, entry=entry,
                                      stop=stop, opened=str(opened.date()), mark=mark,
                                      pnl=side * qty * (mark - entry) + carried))
            details[label] = dict(positions=positions, day_return=float(curve.iloc[-1] / curve.iloc[-2] - 1),
                                  trades=json.loads(trades.to_json(orient="records", date_format="iso")),
                                  current_dd=float(curve.iloc[-1] / curve.max() - 1))
        shorts = trades[(trades.side == -1) & (trades["style"] == "trend")]
        reversions = trades[trades["style"] == "reversion"]
        results.append(dict(version=label, mode="DRY_RUN", start=start, end=str(end)[:10], equity=stats["final"],
                            cost_per_side=cost, funding="zero estimate" if name == "forward" else "archive",
                            drawdown=stats["max_drawdown"], sharpe=stats["sharpe"],
                            closed=len(trades), active=len(book), shorts=len(shorts),
                            losing_shorts=int((shorts.pnl < 0).sum()), short_pnl=shorts.pnl.sum(),
                            reversions=len(reversions), reversion_pnl=reversions.pnl.sum()))
        for suffix, table in (("trades", trades), ("audit", audit), ("equity", curve.to_frame("equity").reset_index())):
            write_atomically(destination / f"{label}-{suffix}.csv", table.to_csv(index=False, lineterminator="\n"))
        write_atomically(destination / f"{label}-positions.json", json.dumps(book, default=str))
    write_atomically(destination / "results.csv", pd.DataFrame(results).to_csv(index=False, lineterminator="\n"))
    if name == "forward":
        accounts = [dict(row, **details.get(row["version"], {})) for row in results]
        payload = dict(mode="DRY_RUN", initial=10000, through=str(end)[:10], accounts=accounts)
        write_atomically(destination / "dashboard.json", json.dumps(payload, allow_nan=False))


def daily_summary(data):
    """Format only a complete, synchronized forward paper snapshot."""
    day = data["through"]
    accounts = data["accounts"]
    if data["mode"] != "DRY_RUN" or [a["version"] for a in accounts] != list(VERSIONS):
        return None
    if any(a["mode"] != "DRY_RUN" or a.get("end") != day for a in accounts):
        return None
    lines = [f"📊 Softronic QuantBot · DRY_RUN · {day} UTC"]
    labels = {"long025": "LONG 0,25%", "long050": "LONG 0,50%"}

    def label(a):
        return labels.get(a["version"], a["version"].upper())

    # Match ties and indicators to the precision visible in Telegram.
    daily = {a["version"]: round(a["day_return"] * 100, 2) or 0.0 for a in accounts}
    best = max(daily.values())
    leaders = [label(a) for a in accounts if daily[a["version"]] == best]
    if best == 0 and not any(daily.values()):
        lines.append("⚪ Sin variación en las seis cuentas")
    else:
        title = "🏆 Ganadora del día" if len(leaders) == 1 else "🏆 Empate del día"
        if best <= 0:
            title = "🔻 Menor caída" if best < 0 else "⚪ Mejor resultado del día"
        names = ", ".join(leaders[:-1]) + " y " + leaders[-1] if len(leaders) > 1 else leaders[0]
        lines.append(f"{title} · {names} · {best:+.2f}%")

    lines.append("\nRentabilidad acumulada · Capital en USDT")
    ranks = {}
    for index, account in enumerate(sorted(accounts, key=lambda a: a["equity"], reverse=True), 1):
        name = label(account)
        today = daily[account["version"]]
        signal = "🟢" if today > 0 else "🔴" if today < 0 else "⚪"
        positions = account["positions"]
        trades = account["trades"]
        entries = sum(t["opened"][:10] == day for t in trades + positions)
        exits = sum(t["closed"][:10] == day for t in trades)
        holdings = ", ".join(("LONG " if p["side"] == 1 else "SHORT ") +
                             p["symbol"].removesuffix("USDT") for p in positions)
        total = account["equity"] / data["initial"] - 1
        rank = ranks.setdefault(round(total * 100, 2), index)
        badge = {1: "🥇", 2: "🥈", 3: "🥉"}.get(rank, f"{rank}.")
        lines.extend(["", f"{badge} {name} · {account['equity']:,.2f}",
                      f"{signal} Hoy {today:+.2f}% · Acum. {total:+.2%}",
                      f"DD actual {account['current_dd']:.2%} · Máx. {account['drawdown']:.2%}",
                      f"Entradas {entries} · Cierres {exits} · Cierres acum. {account['closed']}",
                      f"Abiertas ({len(positions)}) · {holdings or 'Sin posiciones'}"])
    lines.append("\nFinanciación estimada en cero.")
    return "\n".join(lines)


def watch(bootstrap=False, telegram=False):
    """Refresh the independent paper ledger once each completed UTC day."""
    last = None
    notifier = build_notifier(get_settings()) if telegram else None
    print("Comparison Telegram", "enabled" if notifier else "disabled", flush=True)
    pending = None
    while True:
        expected = datetime.now(timezone.utc).date() - pd.Timedelta(days=1)
        if last != expected:
            try:
                if bootstrap:
                    download_baseline()
                last = compare(panel=True).date()
                if notifier and last == expected:
                    data = json.loads((ROOT / "forward" / "dashboard.json").read_bytes())
                    pending = daily_summary(data)
                bootstrap = False
                print("DRY_RUN forward through", last, flush=True)
            except (OSError, ValueError, KeyError) as error:
                print("Panel unavailable or incomplete, retrying in 15 minutes", error, flush=True)
        if pending and last == expected:
            key = f"comparison-{last}"
            if notifier.was_sent(key):
                pending = None
            elif notifier.send(pending, once_key=key):
                print("Comparison Telegram sent", last, flush=True)
                pending = None
        time.sleep(900)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", action="store_true", help="Append closed panel bars with zero estimated funding")
    parser.add_argument("--watch", action="store_true", help="Refresh from local DRY_RUN panel daily")
    parser.add_argument("--bootstrap", action="store_true", help="Cache missing baseline archives for the watcher")
    parser.add_argument("--telegram", action="store_true", help="Send the completed daily paper comparison")
    args = parser.parse_args()
    if args.watch:
        watch(args.bootstrap, args.telegram)
    else:
        compare(args.panel)
