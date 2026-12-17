import pandas as pd
from src.strategies.quant_v2 import signal, stop_fill, capacity
from src.strategies.quant_v2 import features, simulate
from src.strategies.quant_v2 import filtered_signal
from types import SimpleNamespace
import pytest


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
