"""Daily paper portfolio. No credentials, exchange client or live execution path."""
import pandas as pd

from src.risk.turtle_engine import wilder_atr


def features(frame):
    bars = frame.copy()
    if not bars.index.equals(pd.date_range(bars.index.min(), bars.index.max())):
        raise ValueError("Missing or duplicate daily bars")
    if bars[["open", "high", "low", "close", "funding"]].isna().any().any():
        raise ValueError("Incomplete market data")
    bars["atr"] = wilder_atr(bars.high, bars.low, bars.close, 100)
    for name, period, source in [("upper", 20, "high"), ("lower", 20, "low"),
                                 ("exit_high", 10, "high"), ("exit_low", 10, "low")]:
        window = bars[source].shift().rolling(period)
        bars[name] = window.max() if source == "high" else window.min()
    bars["midline"] = bars.close.rolling(20).mean()
    bars["slow"] = bars.close.rolling(100).mean()
    bars["momentum"] = bars.close.pct_change(20)
    bars["previous"] = bars.close.shift()
    bars["slope"] = bars.slow.diff(10)
    bars["volatility"] = wilder_atr(bars.high, bars.low, bars.close, 14) / bars.atr
    return bars


def signal(row, regime, adaptive):
    if not adaptive:
        return (1, "trend") if row.close > row.upper else (0, "no breakout")
    if regime == "bull" and row.close > row.upper and row.momentum > 0:
        return 1, "trend"
    if regime == "bear" and row.close < row.lower and row.momentum < 0:
        return -1, "trend"
    if regime == "range" and abs(row.close - row.midline) > 2 * row.atr:
        return (1 if row.close < row.midline else -1), "reversion"
    return 0, "outside regime entry rules"


def filtered_signal(row, regime, btc):
    """V2.1 gates only new trades, using the completed signal day."""
    side, style = signal(row, regime, True)
    if not side or (side == 1 and style == "trend"):
        return side, style
    if not (0 < row.volatility <= 1.3 and 0 < btc.volatility <= 1.3):
        return 0, "volatility filter"
    if style == "trend":
        if not (btc.slope < 0 and row.slope < 0 and row.close < row.midline < row.slow):
            return 0, "unconfirmed downtrend"
    else:
        if not (abs(row.slope) <= row.atr and abs(row.midline - row.slow) <= 2 * row.atr):
            return 0, "directional market"
        if side * (row.close - row.previous) <= 0:
            return 0, "waiting for reversal"
    return side, style


def stop_fill(side, stop, opening, high, low):
    if side == 1 and low <= stop:
        return min(stop, opening)
    if side == -1 and high >= stop:
        return max(stop, opening)
    return None


def capacity(balance, price, distance, heat, gross):
    if heat >= .04 * balance or gross >= balance or distance <= 0:
        return 0
    units = min(.01 * balance / distance, .10 * balance / price)
    if heat + units * distance > .04 * balance or gross + units * price > balance:
        return 0
    return units


def capital_scale(btc, regime, drawdown):
    """Scale both exposure and stop risk. A 6% closing drawdown locks the paper book."""
    if drawdown >= .06 or regime != "bull" or not (btc.slope > 0 and 0 < btc.volatility <= 1.3):
        return 0.
    return .25 if drawdown >= .03 else .5


def simulate(frames, start, end, adaptive, cost=.003, *, filtered=False, preserve=False,
             long_budget=None):
    if long_budget is not None and (not adaptive or filtered or preserve or long_budget not in (.25, .5)):
        raise ValueError("Expected unfiltered V2 trend longs at quarter or half budget")
    if filtered and not adaptive:
        raise ValueError("V2.1 requires adaptive mode")
    dates = pd.date_range(start, end)
    rows = {key: dict(zip(frame.index, frame.itertuples())) for key, frame in frames.items()}
    wallet = 10000.
    peak = wallet
    locked = False
    book = {}
    curve = {dates[0] - pd.Timedelta(days=1): wallet}
    audit = []
    trades = []

    def close_position(key, fill, cause):
        nonlocal wallet
        side, qty, entry, stop, style, opened, carried = book.pop(key)
        gain = qty * (side * (fill - entry) - cost * fill)
        wallet += gain
        trades.append(dict(symbol=key, side=side, opened=opened, closed=date, style=style,
                           entry=entry, exit=fill, reason=cause, pnl=gain + carried))

    for date in dates:
        yesterday = date - pd.Timedelta(days=1)
        prev = {s: series[yesterday] for s, series in rows.items()}
        today = {s: series[date] for s, series in rows.items()}
        btc = prev["BTCUSDT"]
        if any(pd.isna(r.atr) or r.atr <= 0 for r in prev.values()):
            raise ValueError("Insufficient ATR history")
        regime = "range"
        if btc.close > btc.slow and btc.momentum > .05:
            regime = "bull"
        elif btc.close < btc.slow and btc.momentum < -.05:
            regime = "bear"
        decisions = {}
        candidates = []
        peak = max(peak, curve[yesterday])
        drawdown = (peak - curve[yesterday]) / peak
        locked = locked or (preserve and drawdown >= .06)
        scale = capital_scale(btc, regime, drawdown) if preserve else 1.
        if long_budget is not None:
            scale = long_budget
        if locked:
            scale = 0.
        for s, row in prev.items():
            if not scale:
                reason = "drawdown lock" if locked else "defensive cash"
                if s in book:
                    close_position(s, today[s].open, reason)
                    reason = "exit / " + reason
                decisions[s] = reason
                continue
            if s in book:
                side, qty, entry, stop, style, opened, carried = book[s]
                channel = row.exit_low if side == 1 else row.exit_high
                exit_now = side * (row.close - channel) < 0
                if style == "reversion":
                    exit_now = side * (row.close - row.midline) >= 0 or (date - opened).days >= 5
                if exit_now:
                    close_position(s, today[s].open, style)
                decisions[s] = "exit" if exit_now else "hold"
                continue
            if preserve and not (row.slope > 0 and 0 < row.volatility <= 1.3):
                decisions[s] = "asset trend or volatility"
                continue
            if filtered:
                side, reason = filtered_signal(row, regime, btc)
            else:
                side, reason = signal(row, regime, adaptive)
            if long_budget is not None and (side < 0 or reason == "reversion"):
                side, reason = 0, "outside long trend strategy"
            decisions[s] = reason
            if side:
                score = side * row.momentum if adaptive else (row.close - row.upper) / row.atr
                if reason == "reversion":
                    score = abs(row.close - row.midline) / row.atr
                candidates.append((score, s, side, reason))
        balance = wallet * scale
        for score, s, side, style in sorted(candidates, reverse=True):
            price = today[s].open
            distance = 2 * prev[s].atr
            heat = sum(p[1] * abs(p[2] - p[3]) for p in book.values())
            gross = sum(p[1] * today[k].open for k, p in book.items())
            qty = capacity(balance, price, distance, heat, gross)
            if not qty or price - side * distance <= 0:
                decisions[s] = "risk or invalid stop"
                continue
            fee = qty * price * cost
            wallet -= fee
            book[s] = [side, qty, price, price - side * distance, style, date, -fee]
            decisions[s] = ("long " if side == 1 else "short ") + style
        for s in list(book):
            bar = today[s]
            side, qty, entry, stop = book[s][:4]
            funding = side * qty * bar.open * bar.funding
            wallet -= funding
            book[s][-1] -= funding
            fill = stop_fill(side, stop, bar.open, bar.high, bar.low)
            if fill is not None:
                close_position(s, fill, "stop")
                decisions[s] += " / stop"
        curve[date] = wallet + sum(p[0] * p[1] * (today[k].close - p[2]) for k, p in book.items())
        for s, decision in decisions.items():
            audit.append(dict(date=date, symbol=s, regime=regime, decision=decision,
                              capital_scale=scale, prior_drawdown=drawdown,
                              momentum=prev[s].momentum, close=prev[s].close, atr=prev[s].atr))
    columns = ["symbol", "side", "opened", "closed", "style", "entry", "exit", "reason", "pnl"]
    return pd.Series(curve), pd.DataFrame(trades, columns=columns), pd.DataFrame(audit), book
