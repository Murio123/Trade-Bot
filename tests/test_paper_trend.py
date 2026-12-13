"""PT-1: the paper ledger of the daily trend rule (reports/paper/SPEC.md).

Synthetic prices and fakes only. What matters here is that the live path
decides exactly what the historical evaluation decided, that the account
arithmetic is the one the specification writes down, and that a day is never
recorded twice, invented, or sent as a trading instruction.
"""
from __future__ import annotations

import asyncio
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

import config
import scheduler
from bot import alerts, formatting, handlers
from database import Database
from paper import engine, rule, runner
from tests.test_trend_core import bars_from_closes, regime_closes
from tools import h4_evaluate as h4
from tools import trend_core as tc

UTC = timezone.utc
DAY0 = datetime(2026, 1, 1, tzinfo=UTC)


def _days(n: int) -> list[date]:
    return [(DAY0 + timedelta(days=i)).date() for i in range(n)]


# --- one rule, shared with the evaluation -----------------------------------

def test_the_bot_runs_the_constants_the_evaluation_froze():
    assert rule.SMA_DAYS == tc.PRIMARY_N == 100
    assert rule.HALFLIFE_DAYS == h4.HALFLIFE_DAYS == 30
    assert rule.TARGET_VOL == h4.PRIMARY_TARGET == 0.40
    assert rule.BAND == h4.BAND == 0.10
    assert rule.COST_PER_SIDE == tc.COST_PER_SIDE == 0.00115
    assert rule.ANNUAL_DAYS == tc.ANNUAL_DAYS
    assert tc.sma_state is rule.sma_state and h4.ewma_sigma is rule.ewma_sigma
    assert h4.banded is rule.banded and h4.target_weights is rule.target_weights


def test_the_specification_states_what_the_code_executes():
    with open("reports/paper/SPEC.md", encoding="utf-8") as fh:
        spec = fh.read()
    assert "t_ef0543f189d46be9" in spec
    assert "180 суток" in spec and engine.PERIOD_DAYS == 180
    assert "не меньше 300" in spec and engine.MIN_BARS == 300
    assert "превысила **30%**" in spec and engine.KILL_DRAWDOWN == 0.30
    assert "постоянной доле 0.71" in spec and engine.H3_FRACTION == 0.71
    assert "в пределах 6 часов" in spec and engine.ON_TIME == timedelta(hours=6)


def test_day_by_day_decisions_reproduce_the_evaluated_weights():
    closes = regime_closes(900, seed=7)
    held_by_evaluation = h4.weights(bars_from_closes(closes), rule.TARGET_VOL)
    days = _days(closes.size)
    start = 400
    held = float(held_by_evaluation[start])       # share held during day `start`
    for t in range(start, closes.size - 1):
        d = engine.decide(days[:t + 1], closes[:t + 1])
        held = rule.band_step(held, d.target_weight, rule.BAND)
        assert held == pytest.approx(held_by_evaluation[t + 1], abs=1e-12)
    assert 0.0 < held_by_evaluation[start:].mean() < 1.0   # the test saw both states


def test_a_400_day_window_forecasts_like_the_whole_history():
    closes = regime_closes(2000, seed=3)
    full = rule.ewma_sigma(closes)[-1]
    window = rule.ewma_sigma(closes[-engine.FETCH_BARS:])[-1]
    assert window == pytest.approx(full, rel=1e-3)
    assert rule.sma_state(closes, 100)[-1] == rule.sma_state(closes[-400:], 100)[-1]


def test_no_decision_ever_asks_for_leverage_or_a_short():
    closes = regime_closes(1500, seed=11, noise=0.002)        # very quiet market
    want = rule.desired_weights(rule.sma_state(closes, 100),
                                rule.ewma_sigma(closes), rule.TARGET_VOL)
    assert want.min() >= 0.0 and want.max() <= 1.0 and want.max() == 1.0


# --- candles ----------------------------------------------------------------

def _stamps(n: int) -> list[datetime]:
    return [DAY0 + timedelta(days=i) for i in range(n)]


def test_the_forming_candle_is_not_used():
    stamps, closes = _stamps(320), np.linspace(100, 200, 320)
    now = stamps[-1] + timedelta(hours=3)                 # day 319 still open
    days, used = engine.closed_days(stamps, closes, now)
    assert days[-1] == stamps[-2].date() and used.size == 319
    days, _ = engine.closed_days(stamps, closes, stamps[-1] + timedelta(days=1))
    assert days[-1] == stamps[-1].date()


@pytest.mark.parametrize("damage", ["gap", "duplicate", "offset", "short", "zero"])
def test_a_series_that_cannot_be_trusted_gives_no_decision(damage):
    stamps, closes = _stamps(330), list(np.linspace(100, 200, 330))
    if damage == "gap":
        del stamps[200], closes[200]
    elif damage == "duplicate":
        stamps[200] = stamps[199]
    elif damage == "offset":
        stamps[200] += timedelta(hours=8)
    elif damage == "short":
        stamps, closes = stamps[:250], closes[:250]
    elif damage == "zero":
        closes[200] = 0.0
    with pytest.raises(engine.PaperError):
        engine.closed_days(stamps, closes, stamps[-1] + timedelta(days=2))


# --- the account ------------------------------------------------------------

def _decision(day: date, state: int, target: float) -> engine.Decision:
    return engine.Decision(day, 100.0, 90.0 if state else 110.0, 0.5, state,
                           target, 399)


def _chain(steps, start=date(2026, 3, 1)):
    """steps: (state, target, price) per consecutive day -> recorded rows."""
    rows, prev = [], None
    for i, (state, target, price) in enumerate(steps):
        day = start + timedelta(days=i)
        now = datetime(day.year, day.month, day.day, tzinfo=UTC) + timedelta(days=1, minutes=5)
        prev = engine.build_row(_decision(day, state, target), prev, price,
                                "bybit", now, "BTCUSDT")
        rows.append(prev)
    return rows


def test_the_first_row_starts_from_cash_and_pays_for_the_entry():
    row = _chain([(1, 0.60, 50_000.0)])[0]
    assert row["prev_weight"] == 0.0 and row["weight"] == 0.60
    assert row["equity"] == pytest.approx(1.0 - 0.00115 * 0.60)
    assert row["peak_equity"] == row["equity"] and row["stopped"] is False


def test_equity_follows_the_formula_in_the_specification():
    rows = _chain([(1, 0.60, 50_000.0), (1, 0.64, 55_000.0), (0, 0.0, 52_250.0)])
    e0 = 1.0 - 0.00115 * 0.60
    e1 = e0 * (1.0 + 0.60 * 0.10)                         # band holds 0.60
    e2 = e1 * (1.0 + 0.60 * -0.05) * (1.0 - 0.00115 * 0.60)
    assert [r["weight"] for r in rows] == [0.60, 0.60, 0.0]
    assert [r["equity"] for r in rows] == pytest.approx([e0, e1, e2])
    assert rows[2]["peak_equity"] == pytest.approx(e1)
    paper = engine.curve([r["exec_price"] for r in rows], [r["weight"] for r in rows])
    assert paper == pytest.approx([r["equity"] for r in rows])


def test_a_missed_day_is_held_across_not_reconstructed():
    first = _chain([(1, 1.0, 100.0)])[0]
    day = first["decision_day"] + timedelta(days=3)       # two days lost
    row = engine.build_row(_decision(day, 1, 1.0), first, 120.0, "bybit",
                           datetime(2026, 3, 5, 0, 5, tzinfo=UTC), "BTCUSDT")
    assert row["equity"] == pytest.approx(first["equity"] * 1.2)
    summary = engine.summarise([first, row])
    assert summary["rows"] == 2 and summary["missed_days"] == 2


def test_the_kill_rule_stops_the_account_for_good():
    rows = _chain([(1, 1.0, 100.0), (1, 1.0, 69.0), (1, 1.0, 80.0), (1, 1.0, 200.0)])
    assert rows[1]["stopped"] is True and rows[1]["weight"] == 0.0
    assert rows[1]["equity"] == pytest.approx((1 - 0.00115) * 0.69 * (1 - 0.00115))
    assert all(r["stopped"] and r["weight"] == 0.0 for r in rows[1:])
    assert rows[3]["equity"] == pytest.approx(rows[1]["equity"])     # out for good
    assert engine.summarise(rows)["stopped"] is True


def test_a_fall_of_exactly_thirty_percent_does_not_stop_it():
    rows = _chain([(1, 1.0, 100.0), (1, 1.0, 71.0)])
    assert rows[1]["stopped"] is False and rows[1]["weight"] == 1.0


@pytest.mark.parametrize("price", [0.0, -5.0, float("nan"), float("inf"), None])
def test_a_row_is_not_built_on_a_price_that_is_not_a_price(price):
    with pytest.raises(engine.PaperError):
        engine.build_row(_decision(date(2026, 3, 1), 1, 0.5), None, price,
                         "bybit", DAY0, "BTCUSDT")


def test_a_day_is_not_recorded_twice_or_backwards():
    first = _chain([(1, 0.5, 100.0)])[0]
    for day in (first["decision_day"], first["decision_day"] - timedelta(days=1)):
        with pytest.raises(engine.PaperError):
            engine.build_row(_decision(day, 1, 0.5), first, 100.0, "bybit",
                             DAY0, "BTCUSDT")


def test_the_comparison_accounts_are_computed_on_the_same_prices():
    rows = _chain([(1, 0.5, 100.0), (1, 0.5, 110.0), (0, 0.0, 99.0), (0, 0.0, 90.0)])
    acc = engine.summarise(rows)["accounts"]
    cost = 0.00115
    assert acc["hold"]["total_return"] == pytest.approx((1 - cost) * 0.9 - 1)
    assert acc["h3"]["total_return"] == pytest.approx(
        (1 - cost) * 1.1 * 0.9 * (1 - cost) - 1)
    assert acc["h3_fraction"]["total_return"] == pytest.approx(
        (1 - cost * 0.71) * (1 + 0.71 * 0.1) * (1 - 0.71 * 0.1) * (1 - cost * 0.71) - 1)
    assert acc["paper"]["max_drawdown"] < acc["h3"]["max_drawdown"] \
        < acc["hold"]["max_drawdown"] == pytest.approx(1 - 90 / 110)


def test_the_summary_stops_at_180_days():
    steps = [(1, 1.0, 100.0 + i) for i in range(200)]
    summary = engine.summarise(_chain(steps))
    assert summary["rows"] == 180 and summary["complete"] is True
    assert summary["last"]["exec_price"] == 279.0
    assert engine.summarise([]) == {"rows": 0}


def test_late_rows_are_counted():
    rows = _chain([(1, 1.0, 100.0), (1, 1.0, 101.0)])
    rows[1]["decided_at"] += timedelta(hours=7)
    assert engine.summarise(rows)["late_rows"] == 1


# --- the daily cycle --------------------------------------------------------

class Market:
    def __init__(self, closes, last_open: datetime, price: float):
        self.closes, self.last_open, self.price = np.asarray(closes), last_open, price
        self.active_name = "bybit"
        self.calls = 0

    async def klines(self, interval, limit=300, symbol=None, end_time=None):
        assert interval == "1d" and symbol == "BTCUSDT"
        self.calls += 1
        n = self.closes.size
        opens = [self.last_open - timedelta(days=n - 1 - i) for i in range(n)]
        return pd.DataFrame({"open_time": pd.to_datetime(opens, utc=True),
                             "close": self.closes})

    async def current_price(self, symbol=None):
        return self.price


@pytest.fixture
def sent(monkeypatch):
    box = {"texts": [], "ok": True, "flags": []}

    async def broadcast(bot, text, chat_ids=None, allow_dry_run_alerts=False):
        box["flags"].append(allow_dry_run_alerts)
        if box["ok"]:
            box["texts"].append(text)
        return box["ok"]

    monkeypatch.setattr(alerts, "broadcast", broadcast)
    return box


def _market(n_closed=399, seed=5, price=None):
    """Closed candles up to and including 2026-06-09, plus the forming one."""
    closes = regime_closes(n_closed + 1, seed=seed)
    return Market(closes, datetime(2026, 6, 10, tzinfo=UTC),
                  float(closes[-1]) if price is None else price)


NOW = datetime(2026, 6, 10, 0, 5, tzinfo=UTC)


def _run(market, store, now=NOW, **kw):
    return asyncio.run(runner.run_once(object(), market, now=now, store=store,
                                       allow_memory=True, **kw))


def test_a_day_is_recorded_once_and_announced(sent):
    store, market = Database(dsn=None), _market()
    result = _run(market, store)
    assert result["status"] == "recorded" and result["delivered"] is True
    row = asyncio.run(store.last_paper_decision(engine.STRATEGY, "BTCUSDT"))
    assert row["decision_day"] == date(2026, 6, 9) and row["delivered"] is True
    assert row["venue"] == "bybit" and row["bars_used"] == 399
    assert row["close"] == pytest.approx(market.closes[-2])    # not the forming one
    assert row["exec_price"] == market.price
    assert len(sent["texts"]) == 1 and sent["flags"] == [True]

    for hour in (1, 2, 23):
        assert _run(market, store, now=NOW + timedelta(hours=hour))["status"] == "exists"
    assert market.calls == 1 and len(sent["texts"]) == 1
    assert len(asyncio.run(store.paper_decisions(engine.STRATEGY, "BTCUSDT"))) == 1


def test_the_next_day_continues_from_the_recorded_row(sent):
    store, market = Database(dsn=None), _market()
    _run(market, store)
    closes = np.append(market.closes, market.closes[-1] * 1.03)
    tomorrow = Market(closes, datetime(2026, 6, 11, tzinfo=UTC), float(closes[-2]))
    result = _run(tomorrow, store, now=NOW + timedelta(days=1))
    rows = asyncio.run(store.paper_decisions(engine.STRATEGY, "BTCUSDT"))
    assert result["status"] == "recorded" and len(rows) == 2
    assert rows[1]["prev_weight"] == rows[0]["weight"]
    assert rows[1]["equity"] == pytest.approx(engine.curve(
        [r["exec_price"] for r in rows], [r["weight"] for r in rows])[-1])
    assert "день 2 из 180" in sent["texts"][-1]


def test_without_a_database_nothing_is_recorded_or_sent(sent):
    store, market = Database(dsn=None), _market()
    result = asyncio.run(runner.run_once(object(), market, now=NOW, store=store))
    assert result == {"status": "no_database"}
    assert market.calls == 0 and sent["texts"] == [] and store._mem.paper == []


def test_the_record_does_not_start_on_a_late_decision(sent):
    store, market = Database(dsn=None), _market()
    late = NOW + timedelta(hours=7)
    assert _run(market, store, now=late)["status"] == "waiting_for_start"
    assert market.calls == 0 and store._mem.paper == []


def test_once_started_a_late_day_is_still_recorded(sent):
    store, market = Database(dsn=None), _market()
    _run(market, store)
    closes = np.append(market.closes, market.closes[-1])
    tomorrow = Market(closes, datetime(2026, 6, 11, tzinfo=UTC), float(closes[-1]))
    result = _run(tomorrow, store, now=NOW + timedelta(days=1, hours=15))
    assert result["status"] == "recorded"
    assert engine.summarise(store._mem.paper)["late_rows"] == 1


def test_an_unsent_message_is_retried_without_a_second_row(sent):
    store, market = Database(dsn=None), _market()
    sent["ok"] = False
    assert _run(market, store)["delivered"] is False
    assert _run(market, store, now=NOW + timedelta(hours=1))["status"] == "undelivered"
    sent["ok"] = True
    assert _run(market, store, now=NOW + timedelta(hours=2))["status"] == "resent"
    assert _run(market, store, now=NOW + timedelta(hours=3))["status"] == "exists"
    assert len(store._mem.paper) == 1 and len(sent["texts"]) == 1
    assert store._mem.paper[0]["decided_at"] == NOW        # the decision did not move


def test_stale_candles_are_a_failure_not_a_decision(sent):
    store, market = Database(dsn=None), _market()
    market.last_open = datetime(2026, 6, 8, tzinfo=UTC)   # venue is a day behind
    with pytest.raises(engine.PaperError):
        _run(market, store)
    assert store._mem.paper == [] and sent["texts"] == []


def test_an_empty_ticker_is_a_failure_not_a_free_portfolio(sent):
    store, market = Database(dsn=None), _market(price=0.0)
    with pytest.raises(engine.PaperError):
        _run(market, store)
    assert store._mem.paper == [] and sent["texts"] == []


def test_a_venue_error_reaches_the_scheduler(sent):
    class Down(Market):
        async def klines(self, *a, **kw):
            raise RuntimeError("all market data sources failed")

    store = Database(dsn=None)
    with pytest.raises(RuntimeError):
        _run(Down([1.0], NOW, 1.0), store)
    assert store._mem.paper == []


# --- messages ---------------------------------------------------------------

_ORDER_WORDS = ("покупай", "продавай", "купить", "продать", "открой", "закрой")


def _message(steps):
    rows = _chain(steps)
    return formatting.format_paper_decision(rows[-1], engine.summarise(rows))


def test_the_daily_message_says_what_is_held_and_that_nothing_is_traded():
    text = _message([(1, 0.55, 50_000.0)])
    assert "📝 Бумажный портфель · день 1 из 180" in text
    assert "🟢 В рынке · доля 55%" in text and "Вход: было 0% → стало 55%" in text
    assert "Цена учёта: 50 000 (bybit)" in text
    assert "Реальных ордеров нет" in text and "держать BTC" in text
    assert not any(w in text.lower() for w in _ORDER_WORDS)


def test_the_daily_message_covers_every_kind_of_day():
    held = _message([(1, 0.55, 100.0), (1, 0.60, 101.0)])
    assert "без изменений (расчётная цель 60%, отличие меньше 10 п.п.)" in held
    moved = _message([(1, 0.55, 100.0), (1, 0.70, 101.0)])
    assert "Доля изменена: было 55% → стало 70%" in moved
    out = _message([(1, 0.55, 100.0), (0, 0.0, 101.0)])
    assert "⚪ Вне рынка" in out and "Выход: было 55% → стало 0%" in out
    flat = _message([(0, 0.0, 100.0), (0, 0.0, 101.0)])
    assert "Вчера тоже вне рынка" in flat and "не выше средней" in flat
    dead = _message([(1, 1.0, 100.0), (1, 1.0, 60.0)])
    assert "⛔ Правило выключено" in dead and "🟢" not in dead


def test_the_status_screen_reads_as_a_description():
    empty = formatting.format_paper_status({"rows": 0})
    assert "Записей пока нет" in empty and "Реальных ордеров нет" in empty
    assert "выключен" in formatting.format_paper_status({"rows": 0}, enabled=False)
    text = formatting.format_paper_status(engine.summarise(
        _chain([(1, 0.5, 100.0), (1, 0.5, 110.0), (0, 0.0, 99.0)])))
    assert "День 3 из 180" in text and "Сейчас: ⚪ вне рынка" in text
    for label in ("портфель", "держать BTC", "тренд без расчёта доли",
                  "тренд в постоянной доле 71%"):
        assert f"• {label}:" in text
    assert "промежуточные цифры" in text
    assert not any(w in text.lower() for w in _ORDER_WORDS)


# --- wiring -----------------------------------------------------------------

def _jobs(monkeypatch, enabled: bool):
    monkeypatch.setattr(config, "ENABLE_PAPER_TREND", enabled)
    app = type("App", (), {"bot": object(), "bot_data": {}})()
    return scheduler.build_scheduler(app)


def test_the_job_runs_hourly_and_never_overlaps_itself(monkeypatch):
    job = _jobs(monkeypatch, True).get_job("paper_trend")
    assert job.func is scheduler.paper_trend_job
    fields = {f.name: str(f) for f in job.trigger.fields}
    assert fields["minute"] == "5" and fields["hour"] == "*"
    assert job.coalesce is True and job.max_instances == 1


def test_the_job_can_be_switched_off(monkeypatch):
    assert _jobs(monkeypatch, False).get_job("paper_trend") is None


def test_the_ledger_is_exported_with_the_rest():
    from bot import export
    assert "paper_decisions" in export.DB_TABLES
    store = Database(dsn=None)
    for row in _chain([(1, 0.5, 100.0), (1, 0.5, 101.0)]):
        asyncio.run(store.insert_paper_decision(row))
    exported = asyncio.run(store.export_table("paper_decisions"))
    assert [r["id"] for r in exported] == [1, 2]
    assert export._cell(exported[0]["decision_day"]) == "2026-03-01"


def test_the_paper_command_answers_from_the_ledger(monkeypatch):
    store = Database(dsn=None)
    for row in _chain([(1, 0.5, 100.0), (1, 0.5, 101.0)]):
        asyncio.run(store.insert_paper_decision(row))
    monkeypatch.setattr(runner, "db", store)

    class Msg:
        texts: list[str] = []

        async def reply_text(self, text):
            self.texts.append(text)

    update = type("U", (), {"effective_message": Msg()})()
    asyncio.run(handlers.paper_cmd(update, None))
    assert "День 2 из 180" in Msg.texts[0]
    assert handlers.COMMAND_DISPATCH["paper"] is handlers.paper_cmd
    assert "paper" in dict(handlers.BOT_COMMANDS)
    assert "/paper" in handlers.HELP_TEXT
