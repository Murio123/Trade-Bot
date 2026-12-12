"""Runtime reliability: the failure modes an unattended bot must not have.

Each test pins one defect found by the December 2026 audit — a state in which
the bot kept running while quietly doing the wrong thing.
"""
from __future__ import annotations

import asyncio
import importlib

import pandas as pd
import pytest

import config
import scheduler
from analyzer import exchange
from bot import alerts


# --- helpers ---------------------------------------------------------------

class FakeBot:
    def __init__(self, failing: set[str] | None = None) -> None:
        self.failing = failing or set()
        self.messages: list[dict[str, str]] = []

    async def send_message(self, chat_id: str, text: str) -> None:
        if chat_id in self.failing:
            raise RuntimeError("Forbidden: bot was blocked by the user")
        self.messages.append({"chat_id": chat_id, "text": text})


def _frame(close_times: list[str]) -> pd.DataFrame:
    close = pd.to_datetime(close_times, utc=True)
    return pd.DataFrame({"open_time": close - pd.Timedelta(hours=1),
                         "close_time": close, "close": 1.0})


class FakeBackend:
    def __init__(self, name: str, *, fail_on: set[str] | None = None,
                 empty_on: set[str] | None = None,
                 close_suffix: str = ":00:00") -> None:
        self.name = name
        self.fail_on = fail_on or set()
        self.empty_on = empty_on or set()
        self.close_suffix = close_suffix
        self.klines_calls: list[str] = []
        self.funding_calls: list[dict] = []

    async def klines(self, interval, limit=300, symbol=None, end_time=None):
        self.klines_calls.append(interval)
        if interval in self.fail_on:
            raise RuntimeError(f"{self.name} down for {interval}")
        if interval in self.empty_on:
            return _frame([])
        df = _frame([f"2026-12-01 12{self.close_suffix}"])
        df["venue"] = self.name
        return df

    async def funding_history(self, symbol=None, *, start_time=None,
                              end_time=None, limit=1000):
        self.funding_calls.append({"symbol": symbol, "start_time": start_time,
                                   "end_time": end_time, "limit": limit})
        return [{"fundingTime": 1, "fundingRate": "0.0001"}]


def _client(primary: FakeBackend, secondary: FakeBackend,
            binance: FakeBackend | None = None) -> exchange.MarketClient:
    client = exchange.MarketClient.__new__(exchange.MarketClient)
    client.binance = binance or secondary
    client.bybit = primary
    client.backends = [(primary.name, primary), (secondary.name, secondary)]
    client.active_name = primary.name
    return client


# --- exchange client -------------------------------------------------------

def test_market_client_has_funding_history_pinned_to_binance():
    # The outcome job called this on MarketClient, which did not define it:
    # AttributeError every cycle, swallowed, net_after_costs NULL for every row.
    bybit, binance = FakeBackend("bybit"), FakeBackend("binance")
    client = _client(bybit, binance, binance=binance)
    records = asyncio.run(client.funding_history("BTCUSDT", limit=1000))
    assert records == [{"fundingTime": 1, "fundingRate": "0.0001"}]
    assert binance.funding_calls == [{"symbol": "BTCUSDT", "start_time": None,
                                      "end_time": None, "limit": 1000}]
    assert bybit.funding_calls == []


def test_klines_many_serves_one_analysis_from_one_venue():
    bybit, binance = FakeBackend("bybit"), FakeBackend("binance")
    frames = asyncio.run(_client(bybit, binance).klines_many(["1h", "4h", "1d"]))
    assert {df["venue"].iloc[0] for df in frames.values()} == {"bybit"}
    assert binance.klines_calls == []


def test_klines_many_fails_over_as_a_whole_batch():
    # Per-call failover would have returned 1h/1d from bybit and 4h from binance.
    bybit = FakeBackend("bybit", fail_on={"4h"})
    binance = FakeBackend("binance")
    client = _client(bybit, binance)
    frames = asyncio.run(client.klines_many(["1h", "4h", "1d"]))
    assert {df["venue"].iloc[0] for df in frames.values()} == {"binance"}
    assert client.active_name == "binance"


def test_klines_many_treats_an_empty_frame_as_a_failure():
    bybit = FakeBackend("bybit", empty_on={"1d"})
    binance = FakeBackend("binance")
    frames = asyncio.run(_client(bybit, binance).klines_many(["1h", "1d"]))
    assert {df["venue"].iloc[0] for df in frames.values()} == {"binance"}


def test_close_time_is_one_convention_across_venues():
    # Binance stamps …59.999, Bybit the boundary; the ledger dedups on equality.
    bybit = FakeBackend("bybit", close_suffix=":00:00")
    binance = FakeBackend("binance", close_suffix=":59:59.999")
    a = asyncio.run(_client(bybit, binance).klines("1h"))
    b = asyncio.run(_client(binance, bybit).klines("1h"))
    assert a["close_time"].iloc[0] == pd.Timestamp("2026-12-01 12:00:00", tz="UTC")
    assert b["close_time"].iloc[0] == pd.Timestamp("2026-12-01 13:00:00", tz="UTC")
    assert b["close_time"].iloc[0].microsecond == 0


# --- outbound messages -----------------------------------------------------

def test_broadcast_counts_as_delivered_when_any_chat_received_it(monkeypatch):
    # One blocked recipient used to make the whole signal "undelivered":
    # no cooldown, no journal trade, the alert repeated every candle.
    monkeypatch.setattr(alerts.config, "DRY_RUN", False)
    bot = FakeBot(failing={"222"})
    assert asyncio.run(alerts.broadcast(bot, "hi", chat_ids=["111", "222"])) is True
    assert [m["chat_id"] for m in bot.messages] == ["111"]


def test_broadcast_is_undelivered_when_nobody_received_it(monkeypatch):
    monkeypatch.setattr(alerts.config, "DRY_RUN", False)
    bot = FakeBot(failing={"111", "222"})
    assert asyncio.run(alerts.broadcast(bot, "hi", chat_ids=["111", "222"])) is False


def test_operator_messages_ignore_dry_run(monkeypatch):
    monkeypatch.setattr(alerts.config, "DRY_RUN", True)
    monkeypatch.setattr(alerts.config, "SEND_DRY_RUN_ALERTS", False)
    monkeypatch.setattr(alerts.config, "TELEGRAM_ALERT_CHAT_IDS", ["111"])
    bot = FakeBot()
    assert asyncio.run(alerts.notify_operator(bot, "db lost")) is True
    assert bot.messages == [{"chat_id": "111", "text": "db lost"}]
    # ...while an ordinary broadcast stays silent in the same mode.
    assert asyncio.run(alerts.broadcast(bot, "trade alert")) is False
    assert len(bot.messages) == 1


# --- failure surfacing -----------------------------------------------------

def _app(bot: FakeBot):
    return type("App", (), {"bot": bot, "bot_data": {}})()


def test_repeated_failures_reach_the_operator_once_and_recovery_once(monkeypatch):
    monkeypatch.setattr(scheduler, "_FAILURES", {})
    monkeypatch.setattr(scheduler.config, "OPERATOR_FAILURE_THRESHOLD", 3)
    monkeypatch.setattr(alerts.config, "DRY_RUN", True)
    monkeypatch.setattr(alerts.config, "TELEGRAM_ALERT_CHAT_IDS", ["111"])
    bot = FakeBot()
    app = _app(bot)

    async def scenario():
        for _ in range(5):
            await scheduler._note_failure(app, "анализ swing", RuntimeError("boom"))
        await scheduler._note_success(app, "анализ swing")
        await scheduler._note_success(app, "анализ swing")

    asyncio.run(scenario())
    assert len(bot.messages) == 2
    assert "3 сбоя подряд" in bot.messages[0]["text"]
    assert "RuntimeError: boom" in bot.messages[0]["text"]
    assert "восстановился после 5" in bot.messages[1]["text"]


def test_a_single_failure_is_not_escalated(monkeypatch):
    monkeypatch.setattr(scheduler, "_FAILURES", {})
    monkeypatch.setattr(scheduler.config, "OPERATOR_FAILURE_THRESHOLD", 3)
    monkeypatch.setattr(alerts.config, "TELEGRAM_ALERT_CHAT_IDS", ["111"])
    bot = FakeBot()
    app = _app(bot)

    async def scenario():
        await scheduler._note_failure(app, "анализ swing", RuntimeError("blip"))
        await scheduler._note_success(app, "анализ swing")

    asyncio.run(scenario())
    assert bot.messages == []


def test_analysis_failure_is_counted(monkeypatch):
    monkeypatch.setattr(scheduler, "_FAILURES", {})
    monkeypatch.setattr(scheduler.config, "ENABLE_FORECAST_LEDGER", False)

    async def boom(*args, **kwargs):
        raise RuntimeError("both venues down")

    monkeypatch.setattr(scheduler, "gather_market_context", boom)
    app = type("App", (), {"bot": FakeBot(), "bot_data": {"binance": object()}})()
    asyncio.run(scheduler.analysis_job(app, "swing"))
    assert scheduler._FAILURES == {"анализ swing": 1}


def test_status_summary_names_mode_storage_and_streaks(monkeypatch):
    monkeypatch.setattr(scheduler, "_FAILURES", {"анализ intraday": 4})
    monkeypatch.setattr(scheduler.config, "DRY_RUN", True)
    monkeypatch.setattr(scheduler.config, "SEND_DRY_RUN_ALERTS", False)
    monkeypatch.setattr(scheduler.config, "CONFIG_WARNINGS", ["DRY_RUN='ture' не распознано"])
    text = asyncio.run(scheduler.status_summary(_app(FakeBot()), "💓 Бот работает"))
    assert text.startswith("💓 Бот работает")
    assert "DRY_RUN — торговые алерты НЕ отправляются" in text
    assert "память" in text
    assert "анализ intraday ×4" in text
    assert "DRY_RUN='ture' не распознано" in text


# --- duplicate delivery ----------------------------------------------------

def test_a_candle_another_run_already_recorded_is_not_delivered(monkeypatch):
    # insert_forecast returns None when the UNIQUE constraint refuses the row.
    # The run used to carry on and send the alert a second time.
    sent: list[str] = []

    class Db:
        async def forecast_exists(self, *a, **k):
            return False

        async def signals_today(self, *a, **k):
            return []

        async def last_delivered_signal(self, *a, **k):
            return None

        async def open_trades(self, symbol=None):
            return []

        async def insert_forecast(self, fc):
            return None

        async def insert_signal(self, record):
            raise AssertionError("no signal row for a duplicate candle")

    async def value(v):
        return v

    monkeypatch.setattr(scheduler, "_FAILURES", {})
    monkeypatch.setattr(scheduler.config, "ENABLE_FORECAST_LEDGER", True)
    monkeypatch.setattr(scheduler, "db", Db())
    monkeypatch.setattr(scheduler, "_last_closed_candle_time",
                        lambda *a, **k: value(None))
    monkeypatch.setattr(scheduler, "gather_market_context", lambda *a, **k: value({}))
    monkeypatch.setattr(scheduler, "run_cascade", lambda *a, **k: value(
        {"status": "alert", "score": 9, "symbol": "BTCUSDT"}))
    monkeypatch.setattr(scheduler, "enrich_forecast_with_lifecycle",
                        lambda *a, **k: value({}))
    import signal_engine.forecast_record as fr
    monkeypatch.setattr(fr, "build_forecast_record", lambda *a, **k: {"symbol": "BTCUSDT"})
    monkeypatch.setattr(scheduler, "_maybe_reversal_alert",
                        lambda *a, **k: value(sent.append("reversal")))
    monkeypatch.setattr(scheduler.alerts, "send_signal_alert",
                        lambda bot, text: value(sent.append(text)))
    app = type("App", (), {"bot": FakeBot(), "bot_data": {"binance": object()}})()
    asyncio.run(scheduler.analysis_job(app, "swing"))
    assert sent == []
    assert scheduler._FAILURES == {}, "the run must stop cleanly, not by crashing"


# --- price alerts ----------------------------------------------------------

class _PriceDb:
    def __init__(self) -> None:
        self.triggered: list[int] = []

    async def active_price_alerts(self, symbol):
        return [{"id": 7, "chat_id": "111", "direction": "above",
                 "level": 100.0, "note": None}]

    async def trigger_price_alert(self, alert_id):
        self.triggered.append(alert_id)


class _Price:
    async def current_price(self):
        return 150.0


def _price_app(bot):
    return type("App", (), {"bot": bot, "bot_data": {"binance": _Price()}})()


def test_price_alert_is_delivered_in_dry_run(monkeypatch):
    fake = _PriceDb()
    monkeypatch.setattr(scheduler, "db", fake)
    monkeypatch.setattr(alerts.config, "DRY_RUN", True)
    monkeypatch.setattr(alerts.config, "SEND_DRY_RUN_ALERTS", False)
    bot = FakeBot()
    asyncio.run(scheduler.price_alert_job(_price_app(bot)))
    assert len(bot.messages) == 1 and fake.triggered == [7]


def test_price_alert_stays_armed_when_the_send_fails(monkeypatch):
    fake = _PriceDb()
    monkeypatch.setattr(scheduler, "db", fake)
    monkeypatch.setattr(alerts.config, "DRY_RUN", False)
    asyncio.run(scheduler.price_alert_job(_price_app(FakeBot(failing={"111"}))))
    assert fake.triggered == []


# --- configuration ---------------------------------------------------------

@pytest.mark.parametrize("raw, default, expected, warned", [
    ("true", False, True, False),
    ("0", True, False, False),
    ("ture", True, True, True),     # a typo keeps the safe default…
    ("ture", False, False, True),
    ("", True, True, False),        # …and so does a blank value
    ("  Off ", True, False, False),
])
def test_boolean_settings_never_flip_on_a_typo(monkeypatch, raw, default,
                                               expected, warned):
    monkeypatch.setenv("X_TEST_FLAG", raw)
    monkeypatch.setattr(config, "CONFIG_WARNINGS", [])
    assert config._get_bool("X_TEST_FLAG", default) is expected
    assert bool(config.CONFIG_WARNINGS) is warned


def test_a_mistyped_dry_run_does_not_go_live(monkeypatch):
    monkeypatch.setenv("DRY_RUN", "flase")
    try:
        reloaded = importlib.reload(config)
        assert reloaded.DRY_RUN is True
        assert any("DRY_RUN" in w for w in reloaded.CONFIG_WARNINGS)
    finally:
        monkeypatch.delenv("DRY_RUN")
        importlib.reload(config)


# --- access control --------------------------------------------------------

def _registered_gatekeeper(monkeypatch, allowed, public):
    from telegram.ext import Application

    from bot import handlers
    monkeypatch.setattr(handlers.config, "TELEGRAM_ALLOWED_CHAT_IDS", allowed)
    monkeypatch.setattr(handlers.config, "ALLOW_PUBLIC_ACCESS", public)
    application = Application.builder().token("123456:TEST").build()
    handlers.register_handlers(application)
    return [h for h in application.handlers.get(-1, [])
            if getattr(h, "callback", None) is handlers._gatekeeper]


@pytest.mark.parametrize("allowed, public", [([], False), ([], True), (["111"], False)])
def test_gatekeeper_is_always_installed(monkeypatch, allowed, public):
    # It used to be skipped for an empty whitelist, leaving the bot open to
    # anyone regardless of ALLOW_PUBLIC_ACCESS.
    assert len(_registered_gatekeeper(monkeypatch, allowed, public)) == 1


def test_empty_whitelist_rejects_strangers(monkeypatch):
    from telegram.ext import ApplicationHandlerStop

    from bot import handlers
    monkeypatch.setattr(handlers.config, "TELEGRAM_ALLOWED_CHAT_IDS", [])
    monkeypatch.setattr(handlers.config, "ALLOW_PUBLIC_ACCESS", False)

    class Message:
        def __init__(self):
            self.replies = []

        async def reply_text(self, text):
            self.replies.append(text)

    msg = Message()
    update = type("U", (), {
        "effective_chat": type("C", (), {"id": 999})(),
        "effective_user": type("C", (), {"id": 999})(),
        "callback_query": None, "effective_message": msg})()
    with pytest.raises(ApplicationHandlerStop):
        asyncio.run(handlers._gatekeeper(update, None))
    assert "chat_id: 999" in msg.replies[0]


# --- AI commentary must not hold the alert ---------------------------------

def test_a_slow_ai_call_is_cut_off(monkeypatch):
    from ai import claude

    class Messages:
        async def create(self, **kwargs):
            await asyncio.sleep(5)

    monkeypatch.setattr(claude, "_get_client",
                        lambda: type("C", (), {"messages": Messages()})())
    monkeypatch.setattr(claude.config, "AI_INTERPRET_TIMEOUT_SECONDS", 0.05)

    async def timed():
        loop = asyncio.get_running_loop()
        start = loop.time()
        out = await claude.interpret_signal({"score": 8})
        return out, loop.time() - start

    out, elapsed = asyncio.run(timed())
    assert out == {"confidence": 0.8, "comment": ""}
    assert elapsed < 1.0


def test_time_spent_on_commentary_can_make_an_alert_stale():
    import pipeline
    signal = {"status": "alert", "deliverable": True}
    pipeline._downgrade_stale(signal, {"analysis_type": "INTRADAY"}, 200.0, 180.0)
    assert signal["status"] == "journal" and signal["deliverable"] is False
    assert signal["stale_decision"] is True
    assert "200 с" in signal["no_trade_reasons"][0]


# --- database fallback -----------------------------------------------------

def test_degraded_means_configured_but_on_the_memory_store():
    import database
    unconfigured = database.Database(None)
    assert unconfigured.degraded is False
    assert asyncio.run(unconfigured.try_reconnect()) is False
    configured = database.Database("postgresql://u:p@127.0.0.1:1/none")
    if configured.enabled:
        assert configured.degraded is True


def test_open_trades_can_be_scoped_to_a_symbol():
    import database
    store = database.Database(None)

    async def scenario():
        for symbol in ("BTCUSDT", "ETHUSDT", None):
            await store.insert_trade({"direction": "long", "entry_price": 1.0,
                                      "stop_loss": 0.5, "symbol": symbol})
        everything = await store.open_trades()
        scoped = await store.open_trades("BTCUSDT")
        return everything, scoped

    everything, scoped = asyncio.run(scenario())
    assert len(everything) == 3
    assert sorted(str(t.get("symbol")) for t in scoped) == ["BTCUSDT", "None"]
