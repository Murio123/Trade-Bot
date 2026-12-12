"""The journal must book what a trader could actually have got.

Three ways it used to flatter the strategy, each pinned here:

* the entry was the close of a candle that was already minutes old;
* the R was price-only — no fees, slippage or funding;
* the candle the trade was opened in was never replayed.

Plus the risk brakes that decide whether an alert may go out at all.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

import config
import scheduler
from bot import formatting, journal
from database import Database, _aggregate_journal
from validation.funding import FundingSeries

NOW = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)


def _signal(**over):
    base = {"direction": "long", "entry_price": 100.0, "stop_loss": 95.0,
            "target_1": 105.0, "target_2": 115.0, "timeframe": "4h",
            "symbol": "BTCUSDT", "analysis_type": "SWING"}
    return {**base, **over}


def _frame(start, hours, rows):
    """rows: (high, low) per candle of `hours` length, first opening at start."""
    opens = [start + timedelta(hours=hours * i) for i in range(len(rows))]
    return pd.DataFrame({
        "open_time": pd.to_datetime(opens, utc=True),
        "close_time": pd.to_datetime([o + timedelta(hours=hours) for o in opens],
                                     utc=True),
        "high": [r[0] for r in rows], "low": [r[1] for r in rows],
        "close": [(r[0] + r[1]) / 2 for r in rows]})


# --- entry price -----------------------------------------------------------

def test_trade_is_booked_at_the_live_price_not_the_candle_close(monkeypatch):
    db = Database(dsn=None)
    monkeypatch.setattr("bot.journal.db", db)
    tid = asyncio.run(journal.record_signal_as_trade(
        7, _signal(executable_price_at_decision=101.0)))
    trade = asyncio.run(db.open_trades())[0]
    assert tid == trade["id"]
    assert trade["entry_price"] == 101.0
    assert trade["signal_price"] == 100.0
    assert trade["stop_loss"] == 95.0  # levels stay where the setup put them


def test_a_late_fill_earns_less_r_for_the_same_target():
    on_time = journal._r(100.0, 95.0, 105.0, "long")
    late = journal._r(101.0, 95.0, 105.0, "long")
    assert on_time == 1.0
    assert late == pytest.approx(0.67, abs=0.01)  # 4 points on 6 of risk


def test_signal_without_a_live_price_falls_back_to_its_reference():
    assert journal.booked_entry(_signal()) == (100.0, None)


@pytest.mark.parametrize("live, direction, why", [
    (95.0, "long", "stop"), (94.0, "long", "stop"), (105.5, "long", "TP1"),
    (105.0, "short", "stop"), (94.9, "short", "TP1"),
])
def test_a_setup_that_can_no_longer_be_entered_is_not_booked(live, direction, why):
    levels = ({} if direction == "long"
              else {"stop_loss": 105.0, "target_1": 95.0, "target_2": 85.0})
    entry, refusal = journal.booked_entry(_signal(
        direction=direction, executable_price_at_decision=live, **levels))
    assert entry is None and why in refusal


def test_refused_entry_opens_no_trade(monkeypatch):
    db = Database(dsn=None)
    monkeypatch.setattr("bot.journal.db", db)
    assert asyncio.run(journal.record_signal_as_trade(
        7, _signal(executable_price_at_decision=94.0))) is None
    assert asyncio.run(db.open_trades()) == []


# --- candle window ---------------------------------------------------------

def _trade(opened_at, **over):
    return {"id": 1, "direction": "long", "entry_price": 100.0,
            "stop_loss": 95.0, "tp1": 105.0, "tp2": 115.0, "stage": "open",
            "opened_at": opened_at, **over}


def test_the_candle_the_trade_was_opened_in_is_replayed():
    # Alert at 12:01 on the 12:00 4H candle, which then runs the stop.
    start = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
    df = _frame(start, 4, [(101.0, 94.0), (102.0, 99.0)])
    ev = journal.evaluate_trade(_trade(start + timedelta(minutes=1)), df, 100.0)
    assert ev and ev["closed"]["outcome"] == "loss"
    assert pd.Timestamp(ev["closed"]["exit_time"]) == pd.Timestamp(
        start + timedelta(hours=4))


def test_a_candle_mostly_traded_before_the_entry_is_not_replayed():
    # Manual /signal three hours into the candle: its low printed earlier.
    start = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
    df = _frame(start, 4, [(101.0, 94.0), (102.0, 99.0)])
    assert journal.evaluate_trade(
        _trade(start + timedelta(hours=3)), df, 100.0) is None


def test_candles_closed_before_the_entry_are_ignored():
    start = datetime(2026, 12, 1, 8, 0, tzinfo=timezone.utc)
    df = _frame(start, 4, [(120.0, 90.0), (101.0, 99.0)])
    assert journal.evaluate_trade(
        _trade(start + timedelta(hours=4, minutes=1)), df, 100.0) is None


def test_an_exit_on_the_forming_candle_is_not_stamped_in_the_future():
    start = datetime.now(timezone.utc) - timedelta(minutes=30)
    df = _frame(start, 4, [(101.0, 94.0)])
    ev = journal.evaluate_trade(_trade(start + timedelta(minutes=1)), df, 96.0)
    assert ev["closed"]["exit_time"] <= datetime.now(timezone.utc)


# --- net result ------------------------------------------------------------

def _funding(rate, start, n=12):
    times = [int((start + timedelta(hours=8 * i)).timestamp() * 1000)
             for i in range(n)]
    return FundingSeries.from_records(times, [rate] * n, symbol="BTCUSDT",
                                      exchange="binance")


def test_net_is_gross_minus_fees_slippage_and_funding(monkeypatch):
    monkeypatch.setattr(config, "TAKER_FEE_PCT", 0.05)
    monkeypatch.setattr(config, "SLIPPAGE_PCT", 0.03)
    opened = datetime(2026, 12, 1, 0, 30, tzinfo=timezone.utc)
    trade = _trade(opened, entry_price=100.0, stop_loss=95.0)
    closed = {"pnl_r": 1.0, "exit_time": opened + timedelta(hours=24)}
    # Three settlements at +0.01% while long: the long pays each of them.
    net = journal.net_result(
        trade, closed, _funding(0.0001, datetime(2026, 11, 30, tzinfo=timezone.utc)))
    assert net["funding_modelled"] is True
    assert net["cost_r"] == pytest.approx(0.13 / 100 * 100 / 5)      # 0.026R
    assert net["funding_r"] == pytest.approx(3 * 0.01 / 100 * 100 / 5)  # 0.006R
    assert net["net_r"] == pytest.approx(1.0 - 0.026 - 0.006)


def test_a_tight_stop_makes_the_same_costs_expensive(monkeypatch):
    monkeypatch.setattr(config, "TAKER_FEE_PCT", 0.05)
    monkeypatch.setattr(config, "SLIPPAGE_PCT", 0.03)
    opened = datetime(2026, 12, 1, 0, 30, tzinfo=timezone.utc)
    closed = {"pnl_r": 1.0, "exit_time": opened}
    wide = journal.net_result(_trade(opened, stop_loss=95.0), closed)
    tight = journal.net_result(_trade(opened, stop_loss=99.5), closed)
    assert tight["cost_r"] == pytest.approx(10 * wide["cost_r"])


def test_unknown_funding_is_flagged_not_assumed_zero(monkeypatch):
    opened = datetime(2026, 12, 1, 0, 30, tzinfo=timezone.utc)
    closed = {"pnl_r": -1.0, "exit_time": opened + timedelta(hours=24)}
    for series in (None,  # venue unreachable
                   _funding(0.0001, datetime(2025, 1, 1, tzinfo=timezone.utc))):
        net = journal.net_result(_trade(opened), closed, series)
        assert net["funding_modelled"] is False
        assert net["funding_r"] is None
        assert net["net_r"] == pytest.approx(-1.0 - net["cost_r"])


def test_a_breakeven_exit_still_costs_money():
    opened = datetime(2026, 12, 1, 0, 30, tzinfo=timezone.utc)
    net = journal.net_result(_trade(opened), {"pnl_r": 0.0, "exit_time": opened})
    assert net["net_r"] < 0


def test_a_trade_with_no_risk_has_no_r():
    opened = datetime(2026, 12, 1, tzinfo=timezone.utc)
    net = journal.net_result(_trade(opened, stop_loss=100.0),
                             {"pnl_r": 0.0, "exit_time": opened})
    assert net == {"cost_r": None, "funding_r": None, "net_r": None,
                   "funding_modelled": None}


def test_closing_a_trade_stores_gross_and_net(monkeypatch):
    db = Database(dsn=None)
    monkeypatch.setattr(scheduler, "db", db)
    start = datetime.now(timezone.utc) - timedelta(hours=12)
    tid = asyncio.run(db.insert_trade({
        "direction": "long", "entry_price": 100.0, "stop_loss": 95.0,
        "tp1": 105.0, "tp2": None, "timeframe": "1h", "symbol": config.SYMBOL,
        "opened_at": start + timedelta(minutes=1)}))
    df = _frame(start, 1, [(101.0, 99.0), (106.0, 100.0), (104.0, 103.0)])
    sent: list[str] = []

    class Market:
        async def klines(self, tf, limit=1000):
            return df

        async def funding_history(self, symbol=None, **kw):
            raise RuntimeError("451 geo-blocked")

    async def send(bot, text):
        sent.append(text)
        return True

    monkeypatch.setattr(scheduler.alerts, "send_signal_alert", send)
    app = type("App", (), {"bot": object(), "bot_data": {"binance": Market()}})()
    asyncio.run(scheduler.resolve_trades_job(app))

    row = asyncio.run(db.recent_closed_trades(config.SYMBOL))[0]
    assert row["id"] == tid and row["outcome"] == "win"
    assert row["pnl_r"] == 1.0
    assert row["net_r"] == pytest.approx(1.0 - row["cost_r"])
    assert row["net_r"] < row["pnl_r"]
    assert row["funding_modelled"] is False
    assert pd.Timestamp(row["closed_at"]) == pd.Timestamp(start + timedelta(hours=2))
    assert "После издержек" in sent[-1] and "funding неизвестен" in sent[-1]


# --- journal summary -------------------------------------------------------

def _closed(net, gross=None, outcome=None, funded=True):
    gross = net if gross is None else gross
    outcome = outcome or ("win" if gross > 0 else "loss")
    return {"outcome": outcome, "pnl_r": gross, "net_r": net,
            "funding_modelled": funded}


def test_summary_reports_net_and_an_interval():
    stats = _aggregate_journal([_closed(0.9, 1.0), _closed(-1.1, -1.0),
                                _closed(1.9, 2.0), _closed(-1.1, -1.0)])
    assert stats["total_r"] == 1.0 and stats["net_total_r"] == 0.6
    assert stats["net_n"] == 4 and stats["net_avg_r"] == 0.15
    assert stats["net_ci_low"] < 0 < stats["net_ci_high"]
    text = formatting.format_journal(stats)
    assert "После издержек (4 сд.)" in text
    assert "прибыльность не доказана" in text


def test_summary_of_old_rows_says_net_is_not_available():
    stats = _aggregate_journal([{"outcome": "win", "pnl_r": 1.0}])
    assert stats["net_n"] == 0 and stats["net_avg_r"] is None
    assert "пока нет сделок с учётом издержек" in formatting.format_journal(stats)


def test_summary_counts_trades_missing_funding():
    stats = _aggregate_journal([_closed(0.9, 1.0, funded=False), _closed(0.9, 1.0)])
    assert stats["net_without_funding"] == 1
    assert "У 1 сд. funding неизвестен" in formatting.format_journal(stats)


# --- risk brakes -----------------------------------------------------------

def _loss(hours_ago, r=-1.03, outcome="loss"):
    return {"outcome": outcome, "pnl_r": round(r), "net_r": r,
            "closed_at": NOW - timedelta(hours=hours_ago)}


@pytest.fixture
def brakes(monkeypatch):
    monkeypatch.setattr(config, "DAILY_LOSS_LIMIT_R", 2.0)
    monkeypatch.setattr(config, "LOSS_STREAK_PAUSE", 3)
    monkeypatch.setattr(config, "LOSS_STREAK_PAUSE_HOURS", 24.0)


def test_no_brake_on_a_normal_day(brakes):
    assert journal.loss_brake([], NOW) is None
    assert journal.loss_brake([_loss(1), _loss(30, 2.0, "win")], NOW) is None


def test_daily_stop_trips_on_net_r_lost_today(brakes):
    reason = journal.loss_brake([_loss(1), _loss(3)], NOW)
    assert reason and "за сегодня -2.06R" in reason


def test_daily_stop_ignores_yesterday(brakes):
    # 13h and 20h ago are before 00:00 UTC of a 12:00 "now".
    assert journal.loss_brake([_loss(13), _loss(20)], NOW) is None


def test_streak_pause_trips_and_then_expires(brakes, monkeypatch):
    monkeypatch.setattr(config, "DAILY_LOSS_LIMIT_R", 0.0)
    streak = [_loss(2), _loss(26), _loss(50)]
    assert "убыточных сделок подряд: 3" in journal.loss_brake(streak, NOW)
    assert journal.loss_brake(streak, NOW + timedelta(hours=23)) is None


def test_a_win_or_breakeven_breaks_the_streak(brakes, monkeypatch):
    monkeypatch.setattr(config, "DAILY_LOSS_LIMIT_R", 0.0)
    for middle in (_loss(26, 2.0, "win"), _loss(26, -0.03, "breakeven")):
        assert journal.loss_brake([_loss(2), middle, _loss(50)], NOW) is None


def test_brakes_can_be_switched_off(monkeypatch):
    monkeypatch.setattr(config, "DAILY_LOSS_LIMIT_R", 0.0)
    monkeypatch.setattr(config, "LOSS_STREAK_PAUSE", 0)
    assert journal.loss_brake([_loss(1), _loss(2), _loss(3)], NOW) is None


class _BrokenDb:
    async def open_trades(self, symbol=None):
        raise ConnectionError("pool closed")

    async def recent_closed_trades(self, symbol, limit=50):
        raise ConnectionError("pool closed")


def test_risk_checks_fail_closed_when_the_journal_is_unreadable(monkeypatch, brakes):
    # They used to return "allowed": a limit that lifts itself whenever it
    # cannot be checked is not a limit.
    monkeypatch.setattr("bot.journal.db", _BrokenDb())
    assert asyncio.run(journal.can_open_new_trade("BTCUSDT")) is False
    assert "недоступен" in asyncio.run(journal.risk_pause_reason("BTCUSDT"))


def test_an_alert_is_held_back_while_a_brake_is_on(monkeypatch):
    """Scheduled stream: the run is recorded, the chat gets one operator note
    for the whole pause and no trade alert."""
    from tests.test_dry_run_alerts import FakeBot, FakeDb

    fake_db, bot = FakeDb(), FakeBot()
    delivered: list[str] = []

    async def value(v):
        return v

    monkeypatch.setattr(scheduler, "_FAILURES", {})
    monkeypatch.setattr(scheduler.config, "ENABLE_FORECAST_LEDGER", False)
    monkeypatch.setattr(scheduler.config, "SCORE_JOURNAL_MIN", 5)
    monkeypatch.setattr(scheduler, "db", fake_db)
    monkeypatch.setattr(scheduler, "gather_market_context", lambda *a, **k: value({}))
    monkeypatch.setattr(scheduler, "run_cascade", lambda *a, **k: value(
        {"status": "alert", "score": 9, "symbol": "BTCUSDT"}))
    monkeypatch.setattr(scheduler, "_maybe_reversal_alert", lambda *a, **k: value(None))
    monkeypatch.setattr(scheduler.journal, "has_active_trade",
                        lambda *a, **k: value(False))
    monkeypatch.setattr(scheduler.journal, "risk_pause_reason",
                        lambda *a, **k: value("за сегодня -2.06R"))
    monkeypatch.setattr(scheduler.alerts, "send_signal_alert",
                        lambda b, text: value(delivered.append(text)))
    monkeypatch.setattr(scheduler.alerts.config, "TELEGRAM_ALERT_CHAT_IDS", ["111"])
    app = type("App", (), {"bot": bot, "bot_data": {"binance": object()}})()

    asyncio.run(scheduler.analysis_job(app, "swing"))
    asyncio.run(scheduler.analysis_job(app, "swing"))

    assert delivered == []
    notes = [m for m in bot.messages if "Пауза по риску" in m["text"]]
    assert len(notes) == 1 and "за сегодня -2.06R" in notes[0]["text"]
