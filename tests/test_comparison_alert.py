from src.engine.notifier import TelegramNotifier
from src.strategies.research.compare_v2 import VERSIONS, daily_summary


def test_daily_summary_and_restart(tmp_path):
    day = "2026-12-18"
    trade = dict(opened=day, closed=day)
    row = dict(mode="DRY_RUN", end=day, equity=10100, day_return=.005,
               drawdown=-.04, current_dd=-.01, trades=[trade], closed=1,
               positions=[dict(symbol="ETHUSDT", side=-1, opened=day)])
    data = dict(mode="DRY_RUN", through=day, initial=10000,
                accounts=[dict(row, version=v) for v in VERSIONS])
    message = daily_summary(data)
    assert message.count("SHORT ETH") == 6
    assert "Hoy +0.50% · Acum. +1.00%" in message
    assert "Entradas 2 · Cierres 1" in message
    assert "−4.00%" in message or "-4.00%" in message
    assert len(message) < 4096
    calls = []

    def send(url, fields, timeout):
        calls.append(fields)
        return {"ok": True}

    for _ in range(2):
        bot = TelegramNotifier("test", "1", transport=send, memory=tmp_path / "sent.json")
        bot.send(message, once_key=day)
    assert len(calls) == 1
    data["accounts"][0]["mode"] = "LIVE"
    assert daily_summary(data) is None
    data["accounts"].pop(0)
    assert daily_summary(data) is None


def test_waiting_accounts_do_not_trigger_notifications():
    data = dict(mode="DRY_RUN", through="2026-12-17",
                accounts=[dict(version=v, mode="DRY_RUN", status="waiting") for v in VERSIONS])
    assert daily_summary(data) is None


def test_ranking_and_daily_leaders_are_independent():
    day = "2026-12-18"
    accounts = [dict(version=v, mode="DRY_RUN", end=day, equity=10000, day_return=0,
                     current_dd=0, drawdown=0, trades=[], positions=[], closed=0) for v in VERSIONS]
    data = dict(mode="DRY_RUN", through=day, initial=10000, accounts=accounts)
    assert "Sin variación" in daily_summary(data)
    accounts[1]["equity"] = 10500
    accounts[4]["day_return"] = .012
    message = daily_summary(data)
    assert "🏆 Ganadora del día · LONG 0,25% · +1.20%" in message
    assert message.index("🥇 V2 ") < message.index("🥈 V1 ")
    assert message.count("🥈") == 5
    assert [a["version"] for a in accounts] == list(VERSIONS)
    accounts[5]["day_return"] = .012001
    assert "Empate del día · LONG 0,25% y LONG 0,50%" in daily_summary(data)
    for account in accounts:
        account["day_return"] = -.01
    assert "🏆" not in daily_summary(data)
    assert "Menor caída" in daily_summary(data)
