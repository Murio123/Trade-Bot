"""/export: the bot hands its own data to the owner, and only that.

The research environment cannot reach the production database or the
exchanges; the deployed bot can. These tests pin what leaves, in what shape,
and that the export cannot be turned into a way to read anything else.
"""
from __future__ import annotations

import asyncio
import csv
import gzip
import hashlib
import io
import json
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from bot import export, handlers
from database import Database


def _read(data: bytes) -> list[dict]:
    return list(csv.DictReader(io.StringIO(gzip.decompress(data).decode("utf-8"))))


# --- serialisation ---------------------------------------------------------

def test_csv_keeps_null_distinct_and_times_in_utc():
    rows = [{"id": 1, "at": datetime(2026, 12, 1, 3, 0, tzinfo=timezone.utc),
             "net": None, "reasons": ["a", "б"], "r": float("nan"), "zero": 0}]
    out = _read(export.rows_to_csv_gz(rows))[0]
    assert out == {"id": "1", "at": "2026-12-01T03:00:00+00:00", "net": "",
                   "reasons": '["a", "б"]', "r": "", "zero": "0"}


def test_same_rows_hash_the_same():
    rows = [{"id": i, "v": i * 1.5} for i in range(50)]
    assert export.rows_to_csv_gz(rows) == export.rows_to_csv_gz(rows)


def test_ragged_rows_get_the_union_of_columns():
    assert export.columns_of([{"a": 1}, {"b": 2, "a": 3}]) == ["a", "b"]


def test_oversized_table_is_split_into_ordered_parts():
    rows = [{"id": i, "text": hashlib.sha256(str(i).encode()).hexdigest()}
            for i in range(4000)]
    whole = export.pack("t", rows)
    assert [f.name for f in whole] == ["t.csv.gz"]
    parts = export.pack("t", rows, max_bytes=len(whole[0].data) // 3)
    assert len(parts) > 3 and all(len(p.data) <= len(whole[0].data) // 3 for p in parts)
    assert parts[0].name == "t.part01.csv.gz"
    joined = [r for p in parts for r in _read(p.data)]
    assert [int(r["id"]) for r in joined] == list(range(4000))


def test_manifest_pins_every_file():
    files = export.pack("forecasts", [{"id": 1}, {"id": 2}])
    manifest = json.loads(export.build_manifest("db", files, {"x": 1}).data)
    entry = manifest["files"][0]
    assert entry["name"] == "forecasts.csv.gz" and entry["rows"] == 2
    assert entry["sha256"] == hashlib.sha256(files[0].data).hexdigest()
    assert manifest["kind"] == "db" and manifest["x"] == 1


# --- database --------------------------------------------------------------

def _seeded_db() -> Database:
    db = Database(dsn=None)

    async def seed():
        now = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
        for i, version in enumerate(["2026-07-stage9-1", "2026-07-stage9-1",
                                     "2026-12-audit-1"]):
            await db.insert_forecast({
                "symbol": "BTCUSDT", "analysis_type": "SWING",
                "signal_candle_close_time": now + timedelta(hours=4 * i),
                "strategy_version": version})
        await db.insert_trade({"direction": "long", "entry_price": 100.0,
                               "stop_loss": 95.0, "symbol": "BTCUSDT"})
        await db.insert_signal({"symbol": "BTCUSDT", "score": 8,
                                "direction": "long", "timeframe": "4h"})

    asyncio.run(seed())
    return db


def test_db_export_covers_every_table_and_a_manifest():
    files = asyncio.run(export.export_db(_seeded_db()))
    assert [f.name for f in files] == [
        "forecasts.csv.gz", "forecast_outcomes.csv.gz", "trades_journal.csv.gz",
        "signals.csv.gz", "paper_decisions.csv.gz", "manifest_db.json"]
    assert len(_read(files[0].data)) == 3
    manifest = json.loads(files[-1].data)
    assert manifest["forecasts_by_strategy_version"] == {
        "2026-07-stage9-1": 2, "2026-12-audit-1": 1}
    assert manifest["storage"] == "memory" and "warning" in manifest
    for entry, item in zip(manifest["files"], files):
        assert entry["sha256"] == item.sha256


def test_only_the_whitelisted_tables_can_be_read():
    db = Database(dsn=None)
    for name in ("price_alerts", "user_settings", "pg_shadow",
                 "signals; DROP TABLE signals", ""):
        with pytest.raises(ValueError):
            asyncio.run(db.export_table(name))
    assert set(Database._EXPORTABLE) == set(export.DB_TABLES)


def test_export_does_not_change_the_data():
    db = _seeded_db()
    before = json.dumps(asyncio.run(db.export_table("forecasts")), default=str)
    asyncio.run(export.export_db(db))
    assert json.dumps(asyncio.run(db.export_table("forecasts")), default=str) == before


# --- market history --------------------------------------------------------

HOUR_MS = 3_600_000


class FakeVenue:
    """Serves `total` hourly candles ending now-ish, paged like an exchange."""

    def __init__(self, total: int, price: float = 100.0, fail: bool = False):
        self.total, self.price, self.fail = total, price, fail
        self.calls = 0
        now = int(datetime.now(timezone.utc).timestamp() * 1000)
        self.last_open = now - now % HOUR_MS  # the forming candle
        self.opens = [self.last_open - HOUR_MS * i for i in range(total)][::-1]

    async def klines(self, interval, limit=1000, symbol=None, end_time=None):
        self.calls += 1
        if self.fail:
            raise ConnectionError("451")
        opens = [o for o in self.opens if end_time is None or o <= end_time][-limit:]
        open_time = pd.to_datetime(opens, unit="ms", utc=True)
        return pd.DataFrame({
            "open_time": open_time,
            "close_time": open_time + pd.Timedelta(hours=1) - pd.Timedelta(milliseconds=1),
            "open": self.price, "high": self.price + 1, "low": self.price - 1,
            "close": self.price, "volume": 10.0, "quote_volume": 1000.0})


def _client(*backends):
    return type("C", (), {"backends": list(backends),
                          "active_name": backends[0][0]})()


def test_klines_are_paged_back_and_the_forming_candle_is_dropped():
    venue = FakeVenue(2500)
    df = asyncio.run(export.page_klines(venue, "BTCUSDT", "1h", 5000, pause=0))
    assert venue.calls == 3
    assert len(df) == 2499                      # everything but the forming bar
    assert df["open_time"].is_monotonic_increasing and df["open_time"].is_unique
    assert df["close_time"].iloc[-1] <= pd.Timestamp.now(tz="UTC")
    assert df["close_time"].iloc[0].microsecond == 0   # one close-time convention


def test_klines_respect_the_bar_cap():
    df = asyncio.run(export.page_klines(FakeVenue(2500), "BTCUSDT", "1h", 1200, pause=0))
    assert len(df) == 1200


def test_a_series_comes_from_one_venue_only():
    broken, good = FakeVenue(10, fail=True), FakeVenue(1500, price=200.0)
    venue, df = asyncio.run(export.klines_one_venue(
        _client(("bybit", broken), ("binance", good)), "BTCUSDT", "1h", 3000))
    assert venue == "binance" and set(df["close"]) == {200.0}


def test_no_venue_at_all_is_an_error_not_an_empty_file():
    with pytest.raises(export.ExportError):
        asyncio.run(export.klines_one_venue(
            _client(("bybit", FakeVenue(1, fail=True))), "BTCUSDT", "1h", 10))


class FakeBinanceFunding:
    def __init__(self, n):
        self.records = [{"fundingTime": export.FUNDING_START_MS + 8 * HOUR_MS * i,
                         "fundingRate": "0.0001"} for i in range(n)]

    async def funding_history(self, symbol=None, *, start_time=None, limit=1000):
        return [r for r in self.records if r["fundingTime"] >= start_time][:limit]


class FakeBybitFunding:
    def __init__(self, n):
        self.records = [{"fundingRateTimestamp": str(1_700_000_000_000 + 8 * HOUR_MS * i),
                         "fundingRate": "0.0002"} for i in range(n)]

    async def _get(self, path, params):
        end = params.get("endTime")
        rows = [r for r in self.records
                if end is None or int(r["fundingRateTimestamp"]) <= end]
        return {"list": rows[::-1][:params["limit"]]}


class Refusing:
    async def funding_history(self, *a, **k):
        raise ConnectionError("451 restricted location")


def test_funding_is_paged_to_the_end_and_sorted():
    client = type("C", (), {"binance": FakeBinanceFunding(2300), "bybit": None})()
    venue, rows = asyncio.run(export.funding_one_venue(client, "BTCUSDT", pause=0))
    assert venue == "binance" and len(rows) == 2300
    assert [r["funding_time"] for r in rows] == sorted(r["funding_time"] for r in rows)


def test_funding_falls_back_to_bybit_and_says_so():
    client = type("C", (), {"binance": Refusing(), "bybit": FakeBybitFunding(450)})()
    venue, rows = asyncio.run(export.funding_one_venue(client, "BTCUSDT", pause=0))
    assert venue == "bybit" and len(rows) == 450
    assert rows[0]["funding_rate"] == 0.0002


def test_market_export_names_the_venue_and_survives_a_failed_series(monkeypatch):
    monkeypatch.setattr(export, "MARKET_SYMBOLS", ("BTCUSDT", "ETHUSDT"))
    monkeypatch.setattr(export, "MARKET_FRAMES", (("1h", 50),))
    monkeypatch.setattr(export, "HOURLY_BARS", 50)
    monkeypatch.setattr(export, "PAGE_PAUSE_S", 0)

    class Venue(FakeVenue):
        async def klines(self, interval, limit=1000, symbol=None, end_time=None):
            if symbol == "ETHUSDT":
                raise ConnectionError("delisted")
            return await super().klines(interval, limit, symbol, end_time)

    client = type("C", (), {
        "backends": [("bybit", Venue(200))], "active_name": "bybit",
        "binance": FakeBinanceFunding(30), "bybit": None})()
    files = asyncio.run(export.export_market(client))
    names = [f.name for f in files]
    assert "klines_bybit_BTCUSDT_1h.csv.gz" in names
    assert "funding_binance_BTCUSDT.csv.gz" in names
    assert not any("ETHUSDT_1h" in n for n in names)
    manifest = json.loads(files[-1].data)
    assert any("ETHUSDT" in f for f in manifest["failed"])
    kl = next(e for e in manifest["files"] if e["name"].startswith("klines_"))
    assert kl["venue"] == "bybit" and kl["timeframe"] == "1h"
    assert list(_read(files[names.index("funding_binance_BTCUSDT.csv.gz")].data)[0]) == [
        "funding_time", "funding_rate"]   # the format validation.funding reads


# --- the command -----------------------------------------------------------

class Message:
    def __init__(self):
        self.texts: list[str] = []
        self.documents: list[tuple[str, bytes]] = []

    async def reply_text(self, text):
        self.texts.append(text)

    async def reply_document(self, document, filename):
        self.documents.append((filename, document))


def _run_export(monkeypatch, args, db=None):
    message = Message()
    monkeypatch.setattr(handlers, "db", db or _seeded_db())
    update = type("U", (), {"effective_message": message})()
    context = type("Ctx", (), {"args": args, "bot_data": {},
                               "application": type("A", (), {"bot_data": {}})()})()
    asyncio.run(handlers.export_cmd(update, context))
    return message


def test_export_db_sends_the_files_then_a_summary(monkeypatch):
    message = _run_export(monkeypatch, ["db"])
    assert [name for name, _ in message.documents] == [
        "forecasts.csv.gz", "forecast_outcomes.csv.gz", "trades_journal.csv.gz",
        "signals.csv.gz", "paper_decisions.csv.gz", "manifest_db.json"]
    assert "Отправлено файлов: 6 из 6" in message.texts[-1]


@pytest.mark.parametrize("args", [[], ["users"], ["price_alerts"]])
def test_export_without_a_known_target_sends_nothing(monkeypatch, args):
    message = _run_export(monkeypatch, args)
    assert message.documents == [] and "/export db" in message.texts[0]


def test_export_is_behind_the_access_gate():
    """The handler has no check of its own: it relies on the gatekeeper that
    runs in group -1 before every handler, for every chat."""
    from telegram.ext import Application
    application = Application.builder().token("123456:TEST").build()
    handlers.register_handlers(application)
    gate = [h for h in application.handlers[-1]
            if getattr(h, "callback", None) is handlers._gatekeeper]
    exports = [h for group, hs in application.handlers.items() if group >= 0
               for h in hs if getattr(h, "callback", None) is handlers.export_cmd]
    assert len(gate) == 1 and len(exports) == 1
