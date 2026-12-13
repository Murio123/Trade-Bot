"""Hand the bot's own data to its owner as files, over Telegram.

Why this exists: the research that decides whether the alerts make money
needs two things the research environment cannot reach — the production
database, and exchange history (the exchanges refuse the region that
environment runs in). The deployed bot can reach both, and it already has a
private channel to the owner. So the bot packs the data and sends it to the
chat that asked; nothing leaves through any other route.

Read-only by construction: this module never writes to the database, never
touches a signal or a trade, and exports only a fixed list of tables.

Two exports:

* ``db``     — forecasts, forecast_outcomes, trades_journal, signals.
* ``market`` — candles and realised funding for the perpetuals research uses.

Every export ends with a manifest (row counts, sha256 per file, where the
candles came from) so the receiving side can prove it analysed exactly what
was sent.
"""
from __future__ import annotations

import asyncio
import csv
import gzip
import hashlib
import io
import json
import logging
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Any, Iterable

import pandas as pd

import config

log = logging.getLogger(__name__)

EXPORT_VERSION = "export_v1"

# The only tables an export may read. A name outside this tuple is refused
# before any SQL is built — the command takes no table name from the user.
DB_TABLES = ("forecasts", "forecast_outcomes", "trades_journal", "signals",
             "paper_decisions")

MARKET_SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
# (timeframe, most bars to page back). 1d reaches the listing date of every
# symbol; 4h covers about eight years.
MARKET_FRAMES = (("1d", 3000), ("4h", 18000))
# 1h only for the traded symbol: enough to re-measure every live forecast.
HOURLY_BARS = 12000

PAGE = 1000
PAGE_PAUSE_S = 0.25
# Telegram refuses bot uploads above 50 MB; stay clear of the limit.
MAX_FILE_BYTES = 45 * 1024 * 1024

KLINE_COLUMNS = ["open_time", "close_time", "open", "high", "low", "close",
                 "volume", "quote_volume", "taker_buy_base"]
FUNDING_COLUMNS = ["funding_time", "funding_rate"]
FUNDING_START_MS = 1_567_296_000_000  # 2019-09-01, before the first perp listing


class ExportError(Exception):
    """An export could not be produced; the message is safe to show the owner."""


@dataclass(frozen=True)
class ExportFile:
    name: str
    data: bytes
    rows: int
    meta: dict[str, Any]

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.data).hexdigest()

    def manifest_entry(self) -> dict[str, Any]:
        return {"name": self.name, "rows": self.rows, "bytes": len(self.data),
                "sha256": self.sha256, **self.meta}


# --- serialisation ---------------------------------------------------------

def _cell(value: Any) -> Any:
    """One CSV cell. None stays empty (distinct from 0 and from 'None')."""
    if value is None:
        return ""
    if isinstance(value, pd.Timestamp):
        value = value.to_pydatetime()
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc).isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, default=str, sort_keys=True)
    if isinstance(value, float) and value != value:  # NaN
        return ""
    return value


def columns_of(rows: list[dict[str, Any]]) -> list[str]:
    """Union of keys in first-seen order (memory-store rows are ragged)."""
    seen: dict[str, None] = {}
    for row in rows:
        for key in row:
            seen.setdefault(key)
    return list(seen)


def rows_to_csv_gz(rows: list[dict[str, Any]],
                   columns: list[str] | None = None) -> bytes:
    """Rows -> gzip-compressed CSV with a header, byte-for-byte reproducible
    (no timestamp in the gzip header, so equal data hashes equally)."""
    columns = columns or columns_of(rows)
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        writer.writerow([_cell(row.get(c)) for c in columns])
    raw = io.BytesIO()
    with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
        gz.write(text.getvalue().encode("utf-8"))
    return raw.getvalue()


def pack(stem: str, rows: list[dict[str, Any]], columns: list[str] | None = None,
         meta: dict[str, Any] | None = None,
         max_bytes: int = MAX_FILE_BYTES) -> list[ExportFile]:
    """One file, or several consecutive parts when it would not fit an upload.

    Parts are cut by row order, so concatenating them (minus the repeated
    header) restores the table.
    """
    columns = columns or columns_of(rows)
    meta = dict(meta or {})
    data = rows_to_csv_gz(rows, columns)
    if len(data) <= max_bytes or len(rows) <= 1:
        return [ExportFile(f"{stem}.csv.gz", data, len(rows), meta)]
    parts = -(-len(data) // max_bytes) + 1  # ceil, plus headroom
    size = -(-len(rows) // parts)
    out: list[ExportFile] = []
    for n, start in enumerate(range(0, len(rows), size), start=1):
        chunk = rows[start:start + size]
        out.extend(pack(f"{stem}.part{n:02d}", chunk, columns,
                        {**meta, "part": n}, max_bytes))
    return out


def build_manifest(kind: str, files: Iterable[ExportFile],
                   extra: dict[str, Any] | None = None) -> ExportFile:
    files = list(files)
    body = {
        "export_version": EXPORT_VERSION,
        "kind": kind,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "symbol": config.SYMBOL,
        "strategy_version_now": config.STRATEGY_VERSION,
        "files": [f.manifest_entry() for f in files],
        **(extra or {}),
    }
    data = json.dumps(body, ensure_ascii=False, indent=2, default=str).encode("utf-8")
    return ExportFile(f"manifest_{kind}.json", data, len(files), {})


# --- database --------------------------------------------------------------

def _count_by(rows: list[dict[str, Any]], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        label = str(row.get(key)) if row.get(key) is not None else "null"
        counts[label] = counts.get(label, 0) + 1
    return counts


async def export_db(db) -> list[ExportFile]:
    """Every exportable table, then the manifest."""
    files: list[ExportFile] = []
    extra: dict[str, Any] = {"storage": "postgres" if db.pool else "memory"}
    for table in DB_TABLES:
        rows = await db.export_table(table)
        packed = await asyncio.to_thread(pack, table, rows)
        files.extend(packed)
        if table == "forecasts":
            # Rows of different engine generations must not be pooled; the
            # receiver needs the split before it opens the data.
            extra["forecasts_by_strategy_version"] = _count_by(rows, "strategy_version")
            extra["forecasts_by_analysis_type"] = _count_by(rows, "analysis_type")
    if not db.pool:
        extra["warning"] = ("the bot is on its in-memory store: this is what it "
                            "has seen since the last restart, not the database")
    return files + [build_manifest("db", files, extra)]


# --- market history --------------------------------------------------------

async def page_klines(backend, symbol: str, interval: str, max_bars: int,
                      pause: float = PAGE_PAUSE_S) -> pd.DataFrame:
    """Up to `max_bars` closed candles from ONE venue, oldest first.

    Pages backwards from now. The forming candle is dropped: a bar that is
    still moving has no place in a research dataset.
    """
    frames: list[pd.DataFrame] = []
    end: int | None = None
    total = 0
    while total < max_bars:
        df = await backend.klines(interval, limit=PAGE, symbol=symbol, end_time=end)
        if df is None or len(df) == 0:
            break
        frames.append(df)
        total += len(df)
        first = int(df["open_time"].iloc[0].timestamp() * 1000)
        if len(df) < PAGE or (end is not None and first >= end):
            break
        end = first - 1
        await asyncio.sleep(pause)
    if not frames:
        raise ExportError(f"{symbol} {interval}: биржа не вернула свечей")
    full = (pd.concat(frames).drop_duplicates("open_time")
            .sort_values("open_time").reset_index(drop=True))
    full["close_time"] = full["close_time"].dt.ceil("s")
    full = full[full["close_time"] <= pd.Timestamp.now(tz="UTC")]
    return full.iloc[-max_bars:].reset_index(drop=True)


async def klines_one_venue(client, symbol: str, interval: str,
                           max_bars: int) -> tuple[str, pd.DataFrame]:
    """The whole series from a single exchange — never stitched from two.

    Prices differ between venues by a few dollars; a series that changes
    source halfway has a fake jump in it. The first backend that can serve
    the full series wins and is named in the manifest.
    """
    errors: list[str] = []
    for name, backend in _ordered_backends(client):
        try:
            return name, await page_klines(backend, symbol, interval, max_bars)
        except Exception as exc:  # noqa: BLE001 - try the next venue
            errors.append(f"{name}: {type(exc).__name__}: {str(exc)[:80]}")
    raise ExportError(f"{symbol} {interval}: " + "; ".join(errors))


def _ordered_backends(client) -> list[tuple[str, Any]]:
    backends = list(getattr(client, "backends", None) or [("exchange", client)])
    active = getattr(client, "active_name", None)
    return sorted(backends, key=lambda b: b[0] != active)


def kline_rows(df: pd.DataFrame) -> list[dict[str, Any]]:
    cols = [c for c in KLINE_COLUMNS if c in df.columns]
    return df[cols].to_dict("records")


async def _funding_binance(backend, symbol: str, pause: float) -> list[dict[str, Any]]:
    """Binance pages forward from a start time, oldest first."""
    out: list[dict[str, Any]] = []
    start = FUNDING_START_MS
    while True:
        page = await backend.funding_history(symbol, start_time=start, limit=PAGE)
        if not page:
            break
        out.extend({"funding_time": int(r["fundingTime"]),
                    "funding_rate": float(r["fundingRate"])} for r in page)
        last = int(page[-1]["fundingTime"])
        if len(page) < PAGE or last < start:
            break
        start = last + 1
        await asyncio.sleep(pause)
    return out


async def _funding_bybit(backend, symbol: str, pause: float,
                         max_pages: int = 80) -> list[dict[str, Any]]:
    """Bybit pages backwards from an end time, newest first, 200 a page."""
    out: list[dict[str, Any]] = []
    end: int | None = None
    for _ in range(max_pages):
        params = {"category": "linear", "symbol": symbol, "limit": 200}
        if end is not None:
            params["endTime"] = end
        result = await backend._get("/v5/market/funding/history", params)
        page = (result or {}).get("list", [])
        if not page:
            break
        out.extend({"funding_time": int(r["fundingRateTimestamp"]),
                    "funding_rate": float(r["fundingRate"])} for r in page)
        oldest = min(int(r["fundingRateTimestamp"]) for r in page)
        if len(page) < 200 or (end is not None and oldest >= end):
            break
        end = oldest - 1
        await asyncio.sleep(pause)
    return out


async def funding_one_venue(client, symbol: str,
                            pause: float = PAGE_PAUSE_S) -> tuple[str, list[dict[str, Any]]]:
    """Realised funding settlements from one venue, oldest first.

    Binance is tried first because the project's cost model was calibrated on
    its series; Bybit is the fallback where Binance refuses the region. The
    two are different markets with different rates, so the venue is part of
    the file name and of the manifest, never implied.
    """
    sources = []
    if getattr(client, "binance", None) is not None:
        sources.append(("binance", _funding_binance, client.binance))
    if getattr(client, "bybit", None) is not None:
        sources.append(("bybit", _funding_bybit, client.bybit))
    errors: list[str] = []
    for name, fetch, backend in sources:
        try:
            rows = await fetch(backend, symbol, pause)
        except Exception as exc:  # noqa: BLE001 - try the next venue
            errors.append(f"{name}: {type(exc).__name__}: {str(exc)[:80]}")
            continue
        if rows:
            unique = {r["funding_time"]: r for r in rows}
            return name, [unique[k] for k in sorted(unique)]
        errors.append(f"{name}: пусто")
    raise ExportError(f"funding {symbol}: " + ("; ".join(errors) or "нет источника"))


def market_plan() -> list[tuple[str, str, int]]:
    """(symbol, timeframe, max bars) for every candle file of the export."""
    plan = [(s, tf, bars) for s in MARKET_SYMBOLS for tf, bars in MARKET_FRAMES]
    plan.append((config.SYMBOL, "1h", HOURLY_BARS))
    return plan


async def export_market(client) -> list[ExportFile]:
    """Candles and funding, then the manifest. One failed series does not
    sink the rest: it is listed under `failed` and the others still go out."""
    files: list[ExportFile] = []
    failed: list[str] = []

    for symbol, interval, bars in market_plan():
        try:
            venue, df = await klines_one_venue(client, symbol, interval, bars)
        except ExportError as exc:
            log.warning("market export: %s", exc)
            failed.append(str(exc))
            continue
        meta = {"venue": venue, "symbol": symbol, "timeframe": interval,
                "first_open": _cell(df["open_time"].iloc[0]),
                "last_close": _cell(df["close_time"].iloc[-1])}
        files.extend(await asyncio.to_thread(
            pack, f"klines_{venue}_{symbol}_{interval}", kline_rows(df), None, meta))

    for symbol in dict.fromkeys((*MARKET_SYMBOLS, config.SYMBOL)):
        try:
            venue, rows = await funding_one_venue(client, symbol)
        except ExportError as exc:
            log.warning("market export: %s", exc)
            failed.append(str(exc))
            continue
        meta = {"venue": venue, "symbol": symbol,
                "first": rows[0]["funding_time"], "last": rows[-1]["funding_time"]}
        files.extend(await asyncio.to_thread(
            pack, f"funding_{venue}_{symbol}", rows, FUNDING_COLUMNS, meta))

    if not files:
        raise ExportError("ни один ряд не выгружен: " + "; ".join(failed))
    return files + [build_manifest("market", files, {"failed": failed})]
