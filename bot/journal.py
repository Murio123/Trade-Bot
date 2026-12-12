"""Trade journal: record delivered signals and manage their lifecycle.

What the journal books, and why it is not the number in the alert:

* **Entry** is the price that was actually on the tape when the alert went out
  (`executable_price_at_decision`), not the close of the candle the setup was
  computed on. Nobody can fill at a close that is already minutes old.
* **1R** is the distance from that entry to the stop, so a late fill that
  halves the room to the target shows up as half the R.
* **`pnl_r` is gross** (price only). `net_r` subtracts fees, slippage and
  funding through `validation.trade_costs` — the same arithmetic the research
  tools use, so the journal and the backtest speak one unit.

Lifecycle (single position, stop management — no partial sizing):
    open  -> price hits TP1  -> stop moved to breakeven (stage = tp1)
    tp1   -> price hits TP2  -> closed win
    tp1   -> price falls back to breakeven stop -> closed breakeven (0R)
    open  -> price hits original stop -> closed loss (-1R)

Resolution replays klines from the trade's open time each run, so it is
stateless except for the stored ``stage`` which is used to emit each milestone
notification exactly once. Stale trades expire at market after 21 days.
"""
from __future__ import annotations

import logging
from datetime import timedelta
from typing import Any

import pandas as pd

import config
from database import db, utcnow

log = logging.getLogger(__name__)

EXPIRY_DAYS = 21
_STAGE_RANK = {"open": 0, "tp1": 1, "closed": 2}


async def can_open_new_trade(symbol: str) -> bool:
    """Aggregate risk gate: the three profiles trade the same symbol, and
    each open trade risks RISK_PERCENT — cap their number across profiles.

    Rows with symbol NULL predate the column and are counted against the cap.

    Fail-closed: a risk limit that opens up whenever it cannot be checked is
    not a limit. An unreadable journal means "do not add exposure".
    """
    try:
        open_now = await db.open_trades()
    except Exception as exc:  # noqa: BLE001
        log.warning("can_open_new_trade failed (%s) — refusing new exposure", exc)
        return False
    same = [t for t in open_now if t.get("symbol") in (None, symbol)]
    return len(same) < config.MAX_OPEN_TRADES


def _as_utc(value: Any) -> pd.Timestamp | None:
    if value is None:
        return None
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _trade_r(trade: dict[str, Any]) -> float | None:
    """The R a closed trade contributed: net when it was accounted, else gross."""
    value = trade.get("net_r")
    if value is None:
        value = trade.get("pnl_r")
    return None if value is None else float(value)


def loss_brake(closed: list[dict[str, Any]], now: Any = None) -> str | None:
    """Reason new trade alerts are paused, or None. Pure, for testability.

    `closed` is most-recently-closed first. Two independent brakes:

    * daily stop — trades closed since 00:00 UTC have lost
      `DAILY_LOSS_LIMIT_R` or more in total;
    * streak pause — the last `LOSS_STREAK_PAUSE` closed trades are all
      losses and the latest of them closed less than
      `LOSS_STREAK_PAUSE_HOURS` ago.

    Breakeven exits are not losses for the streak, but their costs do count
    toward the daily total.
    """
    now_ts = _as_utc(now) or _as_utc(utcnow())
    limit = config.DAILY_LOSS_LIMIT_R
    if limit > 0:
        day_start = now_ts.normalize()
        today = [r for r in (_trade_r(t) for t in closed
                             if (_as_utc(t.get("closed_at")) or now_ts) >= day_start)
                 if r is not None]
        day_total = sum(today)
        if today and day_total <= -limit:
            return (f"за сегодня {day_total:+.2f}R по закрытым сделкам "
                    f"(лимит −{limit:g}R), до 00:00 UTC")

    streak = config.LOSS_STREAK_PAUSE
    hours = config.LOSS_STREAK_PAUSE_HOURS
    if streak > 0 and hours > 0 and len(closed) >= streak:
        last = closed[:streak]
        if all(t.get("outcome") == "loss" for t in last):
            latest = _as_utc(last[0].get("closed_at"))
            if latest is not None:
                resume = latest + pd.Timedelta(hours=hours)
                if now_ts < resume:
                    return (f"убыточных сделок подряд: {streak}, "
                            f"пауза до {resume:%d.%m %H:%M} UTC")
    return None


async def risk_pause_reason(symbol: str) -> str | None:
    """Loss brake state from the journal. Fail-closed, like the exposure cap."""
    if config.DAILY_LOSS_LIMIT_R <= 0 and config.LOSS_STREAK_PAUSE <= 0:
        return None
    try:
        closed = await db.recent_closed_trades(symbol, limit=50)
    except Exception as exc:  # noqa: BLE001
        log.warning("risk_pause_reason failed (%s) — pausing new alerts", exc)
        return "журнал сделок недоступен, лимиты убытка проверить нельзя"
    return loss_brake(closed)


async def has_active_trade(symbol: str, analysis_type: str | None,
                           timeframe: str | None = None) -> bool:
    """Delivery guard: an unresolved journal trade for the same symbol and
    profile means the setup is already taken — a new alert would only add a
    duplicate manual trade idea before the first resolves.

    Pre-migration rows with analysis_type NULL are matched by timeframe
    instead. Fail-open: a DB error must never silence real alerts.
    """
    try:
        open_now = await db.open_trades()
    except Exception as exc:  # noqa: BLE001
        log.warning("has_active_trade failed (%s) — not suppressing", exc)
        return False
    for t in open_now:
        if t.get("symbol") not in (None, symbol):
            continue
        t_type = t.get("analysis_type")
        if t_type is not None:
            if t_type == analysis_type:
                return True
        elif timeframe is not None and t.get("timeframe") == timeframe:
            return True
    return False


def booked_entry(signal: dict[str, Any]) -> tuple[float | None, str | None]:
    """(entry price to book, reason to refuse).

    The entry is the live price at decision time when the signal carries one,
    else the signal's reference price (old callers, tests). A trade is refused
    when that price already sits at or beyond the stop or the first target:
    the setup the alert describes can no longer be entered, and booking it at
    the candle close would invent a fill that never existed.
    """
    reference = signal.get("entry_price")
    live = signal.get("executable_price_at_decision")
    try:
        entry = float(live) if live else None
    except (TypeError, ValueError):
        entry = None
    if entry is None or entry <= 0:
        entry = reference
    if entry is None:
        return None, "no entry price"
    stop, tp1 = signal.get("stop_loss"), signal.get("target_1")
    direction = signal.get("direction")
    if direction in ("long", "short") and stop is not None:
        sign = 1 if direction == "long" else -1
        if sign * (entry - stop) <= 0:
            return None, f"live price {entry} is at or beyond the stop {stop}"
        if tp1 is not None and sign * (tp1 - entry) <= 0:
            return None, f"live price {entry} is at or beyond TP1 {tp1}"
    return float(entry), None


async def record_signal_as_trade(signal_id: int, signal: dict[str, Any]) -> int | None:
    # Re-check right before the insert: the scheduler and manual /signal run
    # their guards independently, and both could observe "no active trade"
    # before either records one. Not fully atomic, but it shrinks the race
    # window to this single call without a schema migration.
    if await has_active_trade(signal.get("symbol") or config.SYMBOL,
                              signal.get("analysis_type"),
                              signal.get("timeframe")):
        log.info("signal alert suppressed: active signal already open "
                 "(journal insert skipped for signal #%s)", signal_id)
        return None
    entry, refusal = booked_entry(signal)
    if refusal:
        log.warning("journal trade not opened for signal #%s: %s",
                    signal_id, refusal)
        return None
    try:
        return await db.insert_trade({
            "signal_id": signal_id,
            "direction": signal.get("direction"),
            "entry_price": entry,
            "signal_price": signal.get("entry_price"),
            "stop_loss": signal.get("stop_loss"),
            "target": signal.get("target_1"),
            "tp1": signal.get("target_1"),
            "tp2": signal.get("target_2"),
            "timeframe": signal.get("timeframe"),
            "symbol": signal.get("symbol"),
            "analysis_type": signal.get("analysis_type"),
        })
    except Exception as exc:  # noqa: BLE001
        log.warning("record_signal_as_trade failed: %s", exc)
        return None


def pick_frame(trade: dict[str, Any], frames: dict[str, Any]):
    """Choose the klines frame to replay a trade on.

    Prefer the trade's own timeframe, but only if that history still covers
    the trade's open time (15m frames span ~10 days); otherwise fall back to
    1H, which reaches ~41 days back.
    """
    tf = trade.get("timeframe") or "1h"
    df = frames.get(tf)
    fallback = frames.get("1h")
    if df is None or len(df) == 0:
        return fallback
    opened_at = trade.get("opened_at")
    if opened_at is not None and "open_time" in df.columns:
        ts = pd.Timestamp(opened_at)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        if df["open_time"].iloc[0] > ts and fallback is not None:
            return fallback
    return df


def _r(entry: float, stop: float, exit_price: float, direction: str) -> float:
    risk = abs(entry - stop)
    if risk == 0:
        return 0.0
    sign = 1 if direction == "long" else -1
    return round(sign * (exit_price - entry) / risk, 2)


# How much of a candle may predate the entry and still be replayed. The
# scheduled stream opens a trade a minute or two into a fresh candle, and that
# candle must count: dropping it hid up to a whole bar of stop/target touches.
# A manual /signal taken deep into a candle is different — most of that bar's
# range happened before the entry, and replaying it would resolve the trade on
# prices it never saw.
_PRE_ENTRY_SHARE = 0.10
_PRE_ENTRY_MIN = pd.Timedelta(minutes=5)


def _candles_since(df: pd.DataFrame, opened_at: Any) -> pd.DataFrame:
    """Candles a trade opened at `opened_at` was exposed to."""
    ts = _as_utc(opened_at)
    if ts is None or "open_time" not in df.columns:
        return df
    if "close_time" not in df.columns:
        return df[df["open_time"] >= ts]
    span = df["close_time"] - df["open_time"]
    tolerance = (span * _PRE_ENTRY_SHARE).clip(lower=_PRE_ENTRY_MIN)
    return df[(df["close_time"] > ts) & (df["open_time"] >= ts - tolerance)]


def _exit_time(candle: Any):
    """When an exit seen in `candle` is booked: the candle's close, but never
    in the future — the last bar is still forming when it is replayed."""
    now = utcnow()
    try:
        close = _as_utc(candle["close_time"])
    except (KeyError, IndexError):
        close = None
    if close is None:
        return now
    close = close.to_pydatetime()
    return close if close < now else now


def net_result(trade: dict[str, Any], closed: dict[str, Any],
               funding: Any = None) -> dict[str, Any]:
    """Costs of a closed trade, in R of its actual risk.

    `funding` is a `validation.funding.FundingSeries` or None. The series is
    pinned to Binance and may be unreachable from the deployment region; then
    the net figure is still written, minus fees and slippage only, and flagged
    `funding_modelled=False` so that no report can mistake it for the full
    number. A trade with no measurable risk has no R at all: every field None.
    """
    from validation.funding import FundingError
    from validation.trade_costs import FUNDING_NOT_MODELLED, trade_costs

    empty = {"cost_r": None, "funding_r": None, "net_r": None,
             "funding_modelled": None}
    entry, stop = trade.get("entry_price"), trade.get("stop_loss")
    gross = closed.get("pnl_r")
    opened = _as_utc(trade.get("opened_at"))
    exited = _as_utc(closed.get("exit_time")) or _as_utc(utcnow())
    if None in (entry, stop, gross) or opened is None or entry == stop:
        return empty
    if exited < opened:
        exited = opened
    kwargs = dict(entry_price=float(entry), risk_distance=abs(entry - stop),
                  side=trade.get("direction"), entry_time=opened,
                  exit_time=exited, gross_r=float(gross))
    try:
        try:
            costs = trade_costs(
                funding=FUNDING_NOT_MODELLED if funding is None else funding,
                **kwargs)
        except FundingError as exc:
            # The series does not cover the holding interval (or is otherwise
            # unusable): unknown, and reported as such — never as zero.
            log.info("trade #%s: funding not available (%s)", trade.get("id"), exc)
            costs = trade_costs(funding=FUNDING_NOT_MODELLED, **kwargs)
    except Exception:  # noqa: BLE001 - accounting must not block the close
        log.exception("trade #%s: cost accounting failed", trade.get("id"))
        return empty
    return {
        "cost_r": round(costs.transaction_r, 4),
        "funding_r": round(costs.funding_r, 4) if costs.funding_modelled else None,
        "net_r": round(costs.net_r, 4),
        "funding_modelled": costs.funding_modelled,
    }


def evaluate_trade(trade: dict[str, Any], df: pd.DataFrame,
                   current_price: float) -> dict[str, Any] | None:
    """Replay the trade and return the new events/state, or None if unchanged."""
    direction = trade.get("direction")
    entry = trade.get("entry_price")
    stop = trade.get("stop_loss")
    tp1 = trade.get("tp1") or trade.get("target")
    tp2 = trade.get("tp2")
    opened_at = trade.get("opened_at")
    stored_stage = trade.get("stage") or "open"
    if None in (direction, entry, stop, tp1):
        return None

    candles = _candles_since(df, opened_at)

    long = direction == "long"
    hit_tp1 = False
    cur_stop = stop
    closed: dict[str, Any] | None = None

    for _, c in candles.iterrows():
        high, low = float(c["high"]), float(c["low"])
        if not hit_tp1:
            stop_hit = (low <= stop) if long else (high >= stop)
            tp1_hit = (high >= tp1) if long else (low <= tp1)
            if stop_hit:  # conservative: stop before target within a candle
                closed = {"outcome": "loss", "exit_price": stop,
                          "pnl_r": _r(entry, stop, stop, direction),
                          "exit_time": _exit_time(c)}
                break
            if tp1_hit:
                hit_tp1 = True
                cur_stop = entry  # move to breakeven
                if tp2 is None:   # single-target signal -> TP1 closes the trade
                    closed = {"outcome": "win", "exit_price": tp1,
                              "pnl_r": _r(entry, stop, tp1, direction),
                              "exit_time": _exit_time(c)}
                    break
                # Intra-candle order is unknown: the breakeven stop takes
                # effect from the NEXT candle. Otherwise the very candle that
                # paid +1R at TP1 would close the trade at 0R whenever its low
                # also touched the entry (typical for 1H/4H bars).
                continue
        if hit_tp1 and tp2 is not None:
            be_hit = (low <= cur_stop) if long else (high >= cur_stop)
            tp2_hit = (high >= tp2) if long else (low <= tp2)
            if be_hit:
                closed = {"outcome": "breakeven", "exit_price": cur_stop,
                          "pnl_r": 0.0, "exit_time": _exit_time(c)}
                break
            if tp2_hit:
                closed = {"outcome": "win", "exit_price": tp2,
                          "pnl_r": _r(entry, stop, tp2, direction),
                          "exit_time": _exit_time(c)}
                break

    # Expiry for trades that never resolved.
    if closed is None and opened_at is not None:
        opened_ts = pd.Timestamp(opened_at)
        if opened_ts.tzinfo is None:
            opened_ts = opened_ts.tz_localize("UTC")
        if utcnow() - opened_ts.to_pydatetime() > timedelta(days=EXPIRY_DAYS):
            r = _r(entry, stop, current_price, direction)
            closed = {"outcome": "win" if r > 0 else "loss" if r < 0 else "breakeven",
                      "exit_price": current_price, "pnl_r": r, "expired": True,
                      "exit_time": utcnow()}

    new_stage = "closed" if closed else ("tp1" if hit_tp1 else "open")
    if _STAGE_RANK[new_stage] <= _STAGE_RANK.get(stored_stage, 0):
        return None  # nothing new since last check

    events = []
    if hit_tp1 and _STAGE_RANK.get(stored_stage, 0) < 1:
        events.append({"type": "tp1", "stop": entry})
    if closed:
        events.append({"type": "closed", **closed})

    return {
        "new_stage": new_stage,
        "current_stop": cur_stop,
        "closed": closed,
        "events": events,
    }


async def get_stats(symbol: str) -> dict[str, Any]:
    return await db.journal_stats(symbol)
