"""PT-1: the daily cycle — read candles, decide, record, tell the owner.

`reports/paper/SPEC.md` §4. Everything that touches the outside world for the
paper record lives here; the arithmetic is in `paper/engine.py`. No order is
placed: the only side effects are one ledger row and one Telegram message.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

from bot import alerts, formatting
from database import db
from paper import engine

log = logging.getLogger(__name__)

SYMBOL = "BTCUSDT"                   # §3: the record is BTC/USDT, whatever
                                     # symbol the signal streams are set to


async def run_once(bot, market, *, now: datetime | None = None, store=None,
                   allow_memory: bool = False) -> dict[str, Any]:
    """One pass of the cycle. Safe to call every hour: a day is recorded once.

    Returns a status dict; raises when a decision was due and could not be
    made (the scheduler counts those and tells the operator).
    """
    store = store if store is not None else db
    now = now or datetime.now(timezone.utc)

    # §4.6: a ledger that would vanish on restart is not a ledger.
    if store.pool is None and not allow_memory:
        log.warning("paper: no database connection; nothing is recorded")
        return {"status": "no_database"}

    want = engine.expected_decision_day(now)
    last = await store.last_paper_decision(engine.STRATEGY, SYMBOL)
    if last is not None and last["decision_day"] >= want:
        if last["delivered"]:
            return {"status": "exists"}
        sent = await _announce(bot, store, last)
        return {"status": "resent" if sent else "undelivered"}

    # The record starts on a decision made on time. Starting it with a row
    # booked most of a day late would put an execution error of our own making
    # into the very first step (§7 P4). Later days are recorded late (§4.5).
    if last is None and now - engine._day_close(want) > engine.ON_TIME:
        return {"status": "waiting_for_start"}

    frame = await market.klines("1d", limit=engine.FETCH_BARS, symbol=SYMBOL)
    days, closes = engine.closed_days(frame["open_time"], frame["close"], now)
    if days[-1] != want:
        raise engine.PaperError(
            f"latest closed daily candle is {days[-1]}, expected {want}")
    decision = engine.decide(days, closes)

    price = await market.current_price(SYMBOL)
    venue = getattr(market, "active_name", None) or "unknown"
    row = engine.build_row(decision, last, price, venue, now, SYMBOL)

    row_id = await store.insert_paper_decision(row)
    if row_id is None:                    # another run recorded the day first
        return {"status": "exists"}
    row["id"] = row_id
    log.info("paper: %s state=%s weight=%.3f price=%.2f equity=%.4f",
             row["decision_day"], row["state"], row["weight"],
             row["exec_price"], row["equity"])
    sent = await _announce(bot, store, row)
    return {"status": "recorded", "delivered": sent, "row": row}


async def _announce(bot, store, row: dict[str, Any]) -> bool:
    rows = await store.paper_decisions(engine.STRATEGY, SYMBOL)
    text = formatting.format_paper_decision(row, engine.summarise(rows))
    # Paper means no orders, so DRY_RUN (which silences trade alerts) does not
    # apply: the daily message is the whole point of the mode.
    sent = await alerts.broadcast(bot, text, allow_dry_run_alerts=True)
    if sent:
        await store.mark_paper_delivered(row["id"])
    return sent


async def status(store=None) -> dict[str, Any]:
    store = store if store is not None else db
    rows = await store.paper_decisions(engine.STRATEGY, SYMBOL)
    return engine.summarise(rows)
