"""PT-1: one paper decision a day, and the arithmetic of the paper account.

Executes `reports/paper/SPEC.md` §4–§6 and nothing else. Pure functions over
closed daily candles and ledger rows: no network, no database, no clock of its
own (the caller passes `now`). No order is ever placed anywhere in this
package — the output is a row in a ledger and a message.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any, Iterable, Sequence

import numpy as np

from paper import rule

STRATEGY = "trend_core_h4_v1"        # H4 trial t_ef0543f189d46be9, unchanged
PERIOD_DAYS = 180                    # §4: the verdict reads the first 180 days
MIN_BARS = 300                       # §4.1
FETCH_BARS = 400
KILL_DRAWDOWN = 0.30                 # §6
H3_FRACTION = 0.71                   # §2: comparison account
ON_TIME = timedelta(hours=6)         # §7 P1
DAY = timedelta(days=1)

ACCOUNTS = ("paper", "hold", "h3", "h3_fraction")


class PaperError(Exception):
    """The inputs cannot support a decision. Nothing is recorded."""


@dataclass(frozen=True)
class Decision:
    """What the close of `decision_day` asks for, before the band."""
    decision_day: date
    close: float
    sma: float
    sigma: float
    state: int
    target_weight: float
    bars_used: int


# --- candles ---------------------------------------------------------------

def closed_days(open_times: Iterable[datetime], closes: Iterable[float],
                now: datetime) -> tuple[list[date], np.ndarray]:
    """§4.1: the unbroken run of closed daily candles, oldest first.

    Raises when the series cannot be trusted: a gap, a duplicate, a candle
    that does not start at 00:00 UTC, a non-positive close, too few candles.
    A candle whose day has not ended by `now` is dropped, not used.
    """
    days: list[date] = []
    values: list[float] = []
    for ts, close in zip(open_times, closes):
        ts = _utc(ts)
        if ts.time() != datetime.min.time():
            raise PaperError(f"candle does not open at 00:00 UTC: {ts.isoformat()}")
        if ts + DAY > now:
            continue                                  # still forming
        days.append(ts.date())
        values.append(float(close))
    if len(days) < MIN_BARS:
        raise PaperError(f"{len(days)} closed daily candles, need {MIN_BARS}")
    for a, b in zip(days, days[1:]):
        if b - a != DAY:
            raise PaperError(f"daily series is broken between {a} and {b}")
    arr = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0):
        raise PaperError("daily series holds a non-positive or missing close")
    return days, arr


def decide(days: Sequence[date], closes: np.ndarray) -> Decision:
    """§2: state, forecast and target share from closes up to the last day."""
    c = np.asarray(closes, dtype=float)
    if len(days) != c.size or c.size < MIN_BARS:
        raise PaperError("not enough closed candles for a decision")
    mean = float(rule.sma(c, rule.SMA_DAYS)[-1])
    state = rule.sma_state(c, rule.SMA_DAYS)
    sigma = rule.ewma_sigma(c, rule.HALFLIFE_DAYS)
    want = float(rule.desired_weights(state, sigma, rule.TARGET_VOL)[-1])
    return Decision(decision_day=days[-1], close=float(c[-1]), sma=mean,
                    sigma=float(sigma[-1]), state=int(state[-1]),
                    target_weight=want, bars_used=int(c.size))


# --- the ledger row ----------------------------------------------------------

def build_row(decision: Decision, prev: dict[str, Any] | None, exec_price: float,
              venue: str, now: datetime, symbol: str) -> dict[str, Any]:
    """§5–§6: mark the account to `exec_price`, then move to the new share.

    `prev` is the latest recorded row, whatever day it is from: a missed day
    is not reconstructed, the share recorded last was simply held across it.
    """
    if not (isinstance(exec_price, (int, float)) and math.isfinite(exec_price)
            and exec_price > 0):
        raise PaperError(f"no usable execution price: {exec_price!r}")
    if prev is not None and prev["decision_day"] >= decision.decision_day:
        raise PaperError("a row for this day or a later one already exists")

    if prev is None:
        prev_weight, gross, peak, stopped = 0.0, 1.0, 0.0, False
    else:
        prev_weight = float(prev["weight"])
        gross = float(prev["equity"]) * (
            1.0 + prev_weight * (exec_price / float(prev["exec_price"]) - 1.0))
        peak = float(prev["peak_equity"])
        stopped = bool(prev["stopped"]) or (
            1.0 - gross / max(peak, gross) > KILL_DRAWDOWN)

    weight = 0.0 if stopped else rule.band_step(
        prev_weight, decision.target_weight, rule.BAND)
    equity = gross * (1.0 - rule.COST_PER_SIDE * abs(weight - prev_weight))
    return {
        "strategy": STRATEGY, "symbol": symbol,
        "decision_day": decision.decision_day, "decided_at": now,
        "venue": venue, "close": decision.close, "sma": decision.sma,
        "sigma": decision.sigma, "state": decision.state,
        "target_weight": decision.target_weight, "prev_weight": prev_weight,
        "weight": weight, "exec_price": float(exec_price), "equity": equity,
        "peak_equity": max(peak, equity), "stopped": stopped,
        "delivered": False, "bars_used": decision.bars_used,
    }


# --- reading the ledger back -------------------------------------------------

def curve(prices: Sequence[float], weights: Sequence[float]) -> np.ndarray:
    """§5: the account of anyone holding `weights[i]` after row i."""
    p = np.asarray(prices, dtype=float)
    w = np.asarray(weights, dtype=float)
    out = np.empty(p.size)
    if p.size == 0:
        return out
    out[0] = 1.0 - rule.COST_PER_SIDE * w[0]
    for i in range(1, p.size):
        out[i] = (out[i - 1] * (1.0 + w[i - 1] * (p[i] / p[i - 1] - 1.0))
                  * (1.0 - rule.COST_PER_SIDE * abs(w[i] - w[i - 1])))
    return out


def drawdown(equity: np.ndarray) -> float:
    """Largest fall from a peak reached on the rows themselves."""
    e = np.asarray(equity, dtype=float)
    if e.size == 0:
        return 0.0
    return float(np.max(1.0 - e / np.maximum.accumulate(e)))


def account_weights(rows: Sequence[dict[str, Any]]) -> dict[str, np.ndarray]:
    state = np.array([float(r["state"]) for r in rows])
    return {"paper": np.array([float(r["weight"]) for r in rows]),
            "hold": np.ones(len(rows)), "h3": state,
            "h3_fraction": H3_FRACTION * state}


def in_period(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rows of the first PERIOD_DAYS days, oldest first."""
    ordered = sorted(rows, key=lambda r: r["decision_day"])
    if not ordered:
        return []
    end = ordered[0]["decision_day"] + timedelta(days=PERIOD_DAYS)
    return [r for r in ordered if r["decision_day"] < end]


def summarise(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The four accounts over the recorded rows. A description, not a verdict."""
    ordered = in_period(rows)
    if not ordered:
        return {"rows": 0}
    prices = [float(r["exec_price"]) for r in ordered]
    accounts = {}
    for name, w in account_weights(ordered).items():
        e = curve(prices, w)
        accounts[name] = {"total_return": float(e[-1] - 1.0),
                          "max_drawdown": drawdown(e)}
    first, last = ordered[0]["decision_day"], ordered[-1]["decision_day"]
    span = (last - first).days + 1
    paper_w = account_weights(ordered)["paper"]
    late = sum(1 for r in ordered
               if _utc(r["decided_at"]) - _day_close(r["decision_day"]) > ON_TIME)
    return {
        "rows": len(ordered), "first_day": first, "last_day": last,
        "day_number": span, "period_days": PERIOD_DAYS,
        "missed_days": span - len(ordered), "late_rows": late,
        "changes": int(np.count_nonzero(np.diff(paper_w, prepend=0.0))),
        "days_in_market": int(np.count_nonzero(paper_w > 0)),
        "stopped": any(bool(r["stopped"]) for r in ordered),
        "complete": span >= PERIOD_DAYS,
        "accounts": accounts, "last": ordered[-1],
    }


def expected_decision_day(now: datetime) -> date:
    """The daily candle that closed most recently before `now` (UTC)."""
    return (_utc(now) - DAY).date()


def _day_close(day: date) -> datetime:
    return datetime(day.year, day.month, day.day, tzinfo=timezone.utc) + DAY


def _utc(ts: Any) -> datetime:
    if hasattr(ts, "to_pydatetime"):
        ts = ts.to_pydatetime()
    if ts.tzinfo is None:
        return ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc)
