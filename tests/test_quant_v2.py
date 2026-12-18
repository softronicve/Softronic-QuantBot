import pandas as pd
from src.strategies.quant_v2 import signal, stop_fill, capacity
from src.strategies.quant_v2 import features, simulate
from src.strategies.quant_v2 import filtered_signal
from src.strategies.quant_v2 import capital_scale
from types import SimpleNamespace
import pytest


@pytest.mark.parametrize("budget", [.25, .5])
def test_long_only_replays_ablation_sizing_and_skips_other_regimes(budget):
    dates = pd.date_range("2026-01-01", periods=2)
    bars = pd.DataFrame(dict(open=100., high=103., low=99., close=102., atr=5.,
                             funding=0., upper=101., lower=90., slow=95., momentum=.1,
                             midline=100.), index=dates)
    def replay():
        return simulate({"BTCUSDT": bars}, dates[1], dates[1], True, long_budget=budget)

    position = replay()[3]["BTCUSDT"]
    assert position[:5] == [1, 10 * budget, 100., 90., "trend"]
    bars.loc[dates[0], ["close", "momentum"]] = [85., -.1]
    assert not replay()[3]
    bars.loc[dates[0], "momentum"] = 0.
    assert not replay()[3]


def test_capital_scale():
    btc = SimpleNamespace(slope=1, volatility=1)
    assert capital_scale(btc, "bull", 0) == .5
    assert capital_scale(btc, "bull", .03) == .25
    assert capital_scale(btc, "bull", .06) == 0
    assert capital_scale(btc, "range", 0) == 0
    btc.volatility = 1.6
    assert capital_scale(btc, "bull", 0) == 0


def test_defensive_lock_exits_at_next_open_and_stays_flat():
    dates = pd.date_range("2026-01-01", periods=4)
    bars = pd.DataFrame(dict(open=100., high=102., low=99., close=101., atr=1.,
                             funding=0., upper=100., slow=90., momentum=.1, slope=1.,
                             volatility=1., exit_low=80.), index=dates)
    # A gap through stops on three 5% holdings exceeds the threshold.
    bars.loc[dates[2], ["open", "low"]] = 50.
    frames = {s: bars.copy() for s in ["BTCUSDT", "ETHUSDT", "SOLUSDT", "ADAUSDT"]}
    frames["ADAUSDT"].loc[dates[2], ["open", "low"]] = [100., 99.]
    curve, trades, audit, book = simulate(frames, dates[1], dates[-1], True, filtered=True, preserve=True)
    assert curve.iloc[2] < 9400
    assert not book and len(trades) == 4
    assert trades.iloc[-1].reason == "drawdown lock"
    assert audit.iloc[-1].capital_scale == 0


def test_short_requires_falling_trend_and_calm_volatility():
    row = SimpleNamespace(close=85, lower=90, momentum=-.1, midline=95, slow=100,
                          slope=-1, atr=3, volatility=1, previous=89)
    assert filtered_signal(row, "bear", row) == (-1, "trend")
    row.slope = 1
    assert filtered_signal(row, "bear", row)[0] == 0
    row.slope, row.volatility = -1, 1.5
    assert filtered_signal(row, "bear", row)[0] == 0


def test_reversion_requires_turn_and_flat_trend():
    row = SimpleNamespace(close=93, midline=100, slow=100, slope=0, atr=3,
                          volatility=1, previous=95)
    assert filtered_signal(row, "range", row)[0] == 0
    row.previous = 92
    assert filtered_signal(row, "range", row) == (1, "reversion")
    row.slope = 4
    assert filtered_signal(row, "range", row)[0] == 0


def test_breakout_and_regime():
    row = pd.Series(dict(close=110, upper=105, lower=90, midline=100, atr=2, momentum=.1))
    assert signal(row, "bull", True) == (1, "trend")
    assert signal(row, "bear", True)[0] == 0
    row.close, row.momentum = 85, -.1
    assert signal(row, "bear", True) == (-1, "trend")
    assert signal(row, "range", True) == (1, "reversion")
    assert signal(row, "bear", False)[0] == 0


def test_gap_and_limits():
    assert stop_fill(-1, 105, 110, 115, 99) == 110
    assert stop_fill(1, 95, 100, 105, 94) == 95
    assert capacity(10000, 100, 5, 400, 0) == 0
    assert capacity(10000, 100, 5, 0, 10000) == 0
    assert capacity(10000, 100, 5, 0, 0) == 10


def test_next_open_short_funding_stop_and_no_lookahead():
    dates = pd.date_range("2025-01-01", periods=110)
    bars = pd.DataFrame(dict(open=100., high=101., low=99., close=100., funding=0.), index=dates)
    bars.iloc[-3] = [100., 100., 89., 90., 0.]
    bars.iloc[-2] = [89., 90., 86., 87., .001]
    bars.iloc[-1] = [96., 97., 95., 96., 0.]
    frames = {"BTCUSDT": features(bars)}
    curve, trades, _, book = simulate(frames, dates[-2], dates[-1], True)
    assert not book and len(trades) == 1
    trade = trades.iloc[0]
    assert (trade.side, trade.entry, trade.exit) == (-1, 89., 96.)
    assert trade.pnl == pytest.approx(1000 / 89 * (-7 - .003 * 185 + .089))
    assert curve.iloc[-1] == pytest.approx(10000 + trade.pnl)
    assert simulate(frames, dates[-2], dates[-1], False)[1].empty
    with pytest.raises(ValueError):
        features(bars.drop(dates[10]))
