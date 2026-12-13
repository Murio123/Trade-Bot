"""H3 — the arithmetic of a daily long/flat trend rule.

Executes `reports/h3/SPEC.md` §4–§7 and nothing else. Every constant below is
fixed in that document, which was committed before any price series was
loaded; changing one is a new trial, not an edit.

Pure functions over arrays. No I/O, no clock, no randomness of its own: the
bootstrap seed is a named constant and the shift control is exhaustive.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from validation.cost_sensitivity import bootstrap_ci
from validation.cpcv import CPCVConfig, backtest_paths, combinatorial_splits
from validation.deflated_sharpe import DeflatedSharpeError, pbo, sharpe_stats
from validation.research_dsr import research_deflated_sharpe
from validation.trial_registry import FamilyScope, TrialRegistry

# --- frozen by SPEC.md -------------------------------------------------------
GRID = (50, 100, 200)
PRIMARY_N = 100
WARMUP_BARS = 200                    # §4.7: common to every N
COST_PER_SIDE = 0.00115              # §4.5: 0.10% fee + 0.015% slippage
HOLDOUT_START = "2025-06-01"         # §4: first sealed day, UTC
ANNUAL_DAYS = 365
BOOTSTRAP_BLOCK = 20
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20261213
N_TRIALS = len(GRID)               # §5; the registry is what is actually counted
TARGET_FAMILY = "daily_trend_long_flat"
SHIFT_MIN_DAYS = 30
DSR_THRESHOLD = 0.95
DRAWDOWN_RATIO = 0.5
SHIFT_P_MAX = 0.05
HOLDOUT_MIN_HOLD_DRAWDOWN = 0.20
CPCV_GROUPS = 8
CPCV_TEST_GROUPS = 2
CPCV_EMBARGO = 5
DAY_SECONDS = 86_400

H3_PASS = "H3_PASS"
H3_TIMING_ONLY = "H3_TIMING_ONLY"
H3_FAIL = "H3_FAIL"


class SeriesError(Exception):
    """The price series cannot be used as received (SPEC §3)."""


@dataclass(frozen=True)
class Bars:
    """Daily candles; `t` is the start of the day in unix seconds, UTC."""
    t: np.ndarray
    o: np.ndarray
    h: np.ndarray
    l: np.ndarray
    c: np.ndarray

    def __len__(self) -> int:
        return int(self.t.size)


def make_bars(t: Any, o: Any, h: Any, l: Any, c: Any) -> Bars:
    bars = Bars(np.asarray(t, dtype=np.int64), np.asarray(o, dtype=float),
                np.asarray(h, dtype=float), np.asarray(l, dtype=float),
                np.asarray(c, dtype=float))
    validate_bars(bars)
    return bars


def validate_bars(bars: Bars) -> None:
    """§3: a strict daily grid and sane candles, or the series is refused."""
    n = len(bars)
    if n < 2:
        raise SeriesError(f"{n} bars is not a series")
    for name in ("o", "h", "l", "c"):
        col = getattr(bars, name)
        if col.shape != bars.t.shape:
            raise SeriesError(f"column {name} has {col.size} rows, t has {n}")
        if not np.all(np.isfinite(col)) or np.any(col <= 0):
            raise SeriesError(f"column {name} has a non-positive or non-finite value")
    steps = np.diff(bars.t)
    if np.any(steps != DAY_SECONDS):
        i = int(np.flatnonzero(steps != DAY_SECONDS)[0])
        raise SeriesError(
            f"bar {i + 1} is {int(steps[i])}s after bar {i}; the grid must be "
            f"exactly one day, with no gap and no duplicate")
    if np.any(bars.t % DAY_SECONDS != 0):
        raise SeriesError("bars do not start at 00:00 UTC")
    body_hi = np.maximum(bars.o, bars.c)
    body_lo = np.minimum(bars.o, bars.c)
    if np.any(bars.h < body_hi) or np.any(bars.l > body_lo):
        raise SeriesError("a candle's high/low does not contain its open/close")


def day_index(bars: Bars, date: str) -> int:
    """Index of the first bar on or after `date` (YYYY-MM-DD, UTC)."""
    ts = int(np.datetime64(date, "s").astype(np.int64))
    return int(np.searchsorted(bars.t, ts, side="left"))


# --- the rule ----------------------------------------------------------------

def sma_state(close: np.ndarray, n: int) -> np.ndarray:
    """§4.1: 1 where the close is above its own N-day mean, 0 otherwise.

    The mean includes the day itself. Undefined means flat, never long.
    """
    c = np.asarray(close, dtype=float)
    state = np.zeros(c.size, dtype=float)
    if n < 1 or c.size < n:
        return state
    csum = np.cumsum(np.insert(c, 0, 0.0))
    sma = (csum[n:] - csum[:-n]) / n
    state[n - 1:] = (c[n - 1:] > sma).astype(float)
    return state


def positions(state: np.ndarray, delay: int = 1) -> np.ndarray:
    """§4.2: the state of day t is held from the open of day t+delay."""
    if delay < 1:
        raise ValueError("a decision cannot be executed before it is made")
    s = np.asarray(state, dtype=float)
    pos = np.zeros_like(s)
    pos[delay:] = s[:-delay]
    return pos


def open_returns(open_: np.ndarray) -> np.ndarray:
    """§4.3: r[t] = o[t+1]/o[t] − 1; the last day has no return yet (NaN)."""
    o = np.asarray(open_, dtype=float)
    r = np.full(o.size, np.nan)
    r[:-1] = o[1:] / o[:-1] - 1.0
    return r


def net_returns(pos: np.ndarray, r: np.ndarray, cost: float = COST_PER_SIDE,
                prev_pos: float = 0.0) -> np.ndarray:
    """§4.4: position times the day's return, minus the cost of changing it."""
    p = np.asarray(pos, dtype=float)
    change = np.abs(np.diff(p, prepend=prev_pos))
    return p * np.asarray(r, dtype=float) - cost * change


def hold_returns(r: np.ndarray, cost: float = COST_PER_SIDE) -> np.ndarray:
    """§4.6: bought once at the first open of the segment, at the same cost."""
    return net_returns(np.ones(np.asarray(r).size), r, cost, prev_pos=0.0)


# --- measures ----------------------------------------------------------------

def total_return(net: np.ndarray) -> float:
    return float(np.prod(1.0 + np.asarray(net, dtype=float)) - 1.0)


def max_drawdown(net: np.ndarray) -> float:
    """Largest fall of the compounded curve from a running peak, as a share."""
    equity = np.cumprod(1.0 + np.asarray(net, dtype=float))
    peak = np.maximum.accumulate(np.insert(equity, 0, 1.0))[1:]
    return float(np.max(1.0 - equity / peak)) if equity.size else 0.0


def cagr(net: np.ndarray) -> float:
    n = np.asarray(net).size
    if n == 0:
        return 0.0
    growth = 1.0 + total_return(net)
    return float(growth ** (ANNUAL_DAYS / n) - 1.0) if growth > 0 else -1.0


def risk_adjusted(net: np.ndarray) -> float:
    """Annualised mean over deviation, from the project's one implementation.

    NaN where that implementation refuses: too few days, or a series that
    never moved (a rule that stayed out of the market the whole time).
    """
    try:
        return float(sharpe_stats(net).sharpe * np.sqrt(ANNUAL_DAYS))
    except DeflatedSharpeError:
        return float("nan")


def round_trips(pos: np.ndarray, prev_pos: float = 0.0) -> int:
    """Entries into the market inside the segment."""
    change = np.diff(np.asarray(pos, dtype=float), prepend=prev_pos)
    return int(np.sum(change > 0))


def describe(net: np.ndarray, pos: np.ndarray, prev_pos: float = 0.0) -> dict[str, Any]:
    a = np.asarray(net, dtype=float)
    return {
        "days": int(a.size),
        "mean_daily": float(a.mean()) if a.size else 0.0,
        "sharpe_annual": risk_adjusted(a),
        "total_return": total_return(a),
        "cagr": cagr(a),
        "max_drawdown": max_drawdown(a),
        "time_in_market": float(np.mean(pos)) if a.size else 0.0,
        "round_trips": round_trips(pos, prev_pos),
    }


def shift_control(pos: np.ndarray, r: np.ndarray, cost: float = COST_PER_SIDE,
                  min_shift: int = SHIFT_MIN_DAYS) -> dict[str, Any]:
    """§5: is the timing better than the same exposure placed elsewhere?

    The position series is rotated against the returns by every offset from
    `min_shift` to `n − min_shift`. Rotation keeps the share of time in the
    market and every holding length, and breaks only their alignment with the
    market. Costs use the circular change count, identical for every rotation
    and for the observed series, so the comparison is exposure against
    exposure.

    Known and accepted bias, against the rule: a trend rule lags, so the same
    positions moved a few weeks earlier fit the market better than the
    observed ones. Rotations just short of a full turn do exactly that and
    count against the rule. On a market that does not repeat itself this is
    a small share of all rotations.
    """
    p = np.asarray(pos, dtype=float)
    ret = np.asarray(r, dtype=float)
    n = p.size
    if ret.size != n:
        raise ValueError("positions and returns differ in length")
    if n < 2 * min_shift + 1:
        raise ValueError(f"{n} days is too short for a shift control")
    switches = float(np.sum(np.abs(p - np.roll(p, 1))))
    cost_per_day = cost * switches / n
    observed = float(p @ ret) / n - cost_per_day
    shifts = np.arange(min_shift, n - min_shift + 1)
    means = np.array([float(np.roll(p, int(k)) @ ret) / n for k in shifts])
    means -= cost_per_day
    at_least = int(np.sum(means >= observed))
    return {
        "observed_mean_daily": observed,
        "n_shifts": int(shifts.size),
        "shifts_at_least_observed": at_least,
        "p_value": (at_least + 1) / (shifts.size + 1),
        "shift_mean_median": float(np.median(means)),
        "shift_mean_q95": float(np.quantile(means, 0.95)),
    }


def mean_ci(net: np.ndarray) -> tuple[float, float]:
    """§5: 95% moving-block bootstrap interval of the mean daily net return."""
    return bootstrap_ci(net, block=BOOTSTRAP_BLOCK, n_resamples=BOOTSTRAP_RESAMPLES,
                        alpha=0.05, seed=BOOTSTRAP_SEED)


# --- segments ----------------------------------------------------------------

@dataclass(frozen=True)
class Segment:
    """One evaluated stretch: returns, and each configuration's net series."""
    lo: int
    hi: int                                  # exclusive
    r: np.ndarray
    pos: dict[int, np.ndarray]
    prev_pos: dict[int, float]
    net: dict[int, np.ndarray]
    hold: np.ndarray


def history_bounds(bars: Bars) -> tuple[int, int]:
    """§4: from the 201st bar up to, not including, the first sealed day."""
    hi = min(day_index(bars, HOLDOUT_START), len(bars) - 1)
    if hi - WARMUP_BARS < 2 * SHIFT_MIN_DAYS + 1:
        raise SeriesError(
            f"only {max(hi - WARMUP_BARS, 0)} evaluable days before "
            f"{HOLDOUT_START}; the history segment is empty")
    return WARMUP_BARS, hi


def holdout_bounds(bars: Bars) -> tuple[int, int]:
    """§4: sealed days that already have a next open."""
    lo = max(day_index(bars, HOLDOUT_START), WARMUP_BARS)
    return lo, len(bars) - 1


def build_segment(bars: Bars, lo: int, hi: int, *, grid: tuple[int, ...] = GRID,
                  cost: float = COST_PER_SIDE, delay: int = 1) -> Segment:
    """Compute every configuration on [lo, hi) and nothing outside it.

    Positions are derived from closes strictly before each day, so slicing
    after the fact would be equivalent — but the returns of days at or beyond
    `hi` are never formed here, which is what keeps a sealed stretch sealed.
    """
    if not (0 < lo < hi <= len(bars) - 1):
        raise SeriesError(f"segment [{lo}, {hi}) is outside the series")
    r = bars.o[lo + 1:hi + 1] / bars.o[lo:hi] - 1.0
    pos: dict[int, np.ndarray] = {}
    prev: dict[int, float] = {}
    net: dict[int, np.ndarray] = {}
    for n in grid:
        full = positions(sma_state(bars.c[:hi], n), delay)
        pos[n] = full[lo:hi]
        prev[n] = float(full[lo - 1])
        net[n] = net_returns(pos[n], r, cost, prev[n])
    return Segment(lo=lo, hi=hi, r=r, pos=pos, prev_pos=prev, net=net,
                   hold=hold_returns(r, cost))


# --- verdicts ----------------------------------------------------------------

def history_criteria(seg: Segment, *, registry: TrialRegistry,
                     trial_id: str) -> dict[str, Any]:
    """§6: C1–C5 for the primary configuration.

    The deflation counts trials from the registry rather than from a constant
    in this file: three are declared for this family today, and a later
    variant of the rule raises the count for every result measured after it.
    """
    net = seg.net[PRIMARY_N]
    lo, hi = mean_ci(net)
    deflated = research_deflated_sharpe(
        net, registry=registry, scope=FamilyScope(target_family=TARGET_FAMILY),
        trial_id=trial_id)
    dsr = deflated.dsr
    dd, hold_dd = max_drawdown(net), max_drawdown(seg.hold)
    shift = shift_control(seg.pos[PRIMARY_N], seg.r)
    plateau = {
        n: {"mean_daily": float(seg.net[n].mean()),
            "max_drawdown": max_drawdown(seg.net[n])}
        for n in GRID if n != PRIMARY_N}
    return {
        "mean_daily": float(net.mean()), "ci": [lo, hi],
        "dsr": dsr.dsr, "dsr_trials": dsr.n_trials, "dsr_detail": deflated.as_dict(),
        "max_drawdown": dd, "hold_max_drawdown": hold_dd,
        "shift": shift, "plateau": plateau,
        "C1": bool(lo > 0.0),
        "C2": bool(dsr.dsr >= DSR_THRESHOLD),
        "C3": bool(dd <= DRAWDOWN_RATIO * hold_dd),
        "C4": bool(shift["p_value"] <= SHIFT_P_MAX),
        "C5": bool(all(v["mean_daily"] > 0.0 and v["max_drawdown"] < hold_dd
                       for v in plateau.values())),
    }


def history_verdict(criteria: dict[str, Any]) -> str:
    timing = all(criteria[k] for k in ("C1", "C2", "C4", "C5"))
    if timing and criteria["C3"]:
        return H3_PASS
    return H3_TIMING_ONLY if timing else H3_FAIL


def holdout_criteria(seg: Segment) -> dict[str, Any]:
    """§7: S1 and, when the benchmark fell far enough, S2."""
    net = seg.net[PRIMARY_N]
    total, hold_total = total_return(net), total_return(seg.hold)
    dd, hold_dd = max_drawdown(net), max_drawdown(seg.hold)
    s1 = total > 0.0 if hold_total > 0.0 else total > hold_total
    s2_evaluated = hold_dd >= HOLDOUT_MIN_HOLD_DRAWDOWN
    return {
        "total_return": total, "hold_total_return": hold_total,
        "max_drawdown": dd, "hold_max_drawdown": hold_dd,
        "S1": bool(s1), "S2_evaluated": bool(s2_evaluated),
        "S2": bool(dd <= DRAWDOWN_RATIO * hold_dd) if s2_evaluated else None,
    }


def final_verdict(on_history: str, holdout: dict[str, Any]) -> str:
    """§7: the sealed stretch can lower a verdict, never raise it."""
    if on_history == H3_FAIL or not holdout["S1"]:
        return H3_FAIL
    if on_history == H3_PASS and holdout["S2"] is False:
        return H3_TIMING_ONLY
    return on_history


# --- description only (§9) ---------------------------------------------------

def by_year(bars: Bars, seg: Segment, n: int = PRIMARY_N) -> list[dict[str, Any]]:
    years = bars.t[seg.lo:seg.hi].astype("datetime64[s]").astype("datetime64[Y]")
    rows = []
    for y in np.unique(years):
        m = years == y
        rows.append({"year": str(y), "days": int(m.sum()),
                     "strategy": total_return(seg.net[n][m]),
                     "hold": total_return(seg.r[m]),
                     "time_in_market": float(seg.pos[n][m].mean())})
    return rows


def cost_sensitivity(bars: Bars, lo: int, hi: int,
                     multipliers: tuple[float, ...] = (0.0, 1.0, 2.0, 3.0),
                     ) -> list[dict[str, Any]]:
    rows = []
    for m in multipliers:
        seg = build_segment(bars, lo, hi, grid=(PRIMARY_N,), cost=COST_PER_SIDE * m)
        net = seg.net[PRIMARY_N]
        rows.append({"multiplier": m, "mean_daily": float(net.mean()),
                     "total_return": total_return(net),
                     "sharpe_annual": risk_adjusted(net)})
    return rows


def selection_cv(seg: Segment) -> dict[str, Any]:
    """Pick N on the training days, score it on the test days.

    The rule itself fits nothing, so the only thing cross-validation can test
    is the choice of N. A day is an event spanning its own open to the next
    one, so neighbouring days touch and the purge drops them at group edges.
    """
    n_days = seg.r.size
    spans = np.column_stack([np.arange(n_days), np.arange(n_days) + 1])
    geometry = combinatorial_splits(spans, CPCVConfig(
        n_groups=CPCV_GROUPS, n_test_groups=CPCV_TEST_GROUPS,
        embargo_bars=CPCV_EMBARGO, purge_bars=0, holdout_idx_lo=None))

    def score(train_idx: np.ndarray, test_idx: np.ndarray) -> float:
        best = max(GRID, key=lambda n: float(seg.net[n][train_idx].mean()))
        return float(seg.net[best][test_idx].mean())

    paths = backtest_paths(geometry, score)
    in_sample = np.array([[float(seg.net[n][s.train_idx].mean()) for n in GRID]
                          for s in geometry.splits])
    out_sample = np.array([[float(seg.net[n][s.test_idx].mean()) for n in GRID]
                           for s in geometry.splits])
    picks = [GRID[int(np.argmax(row))] for row in in_sample]
    return {"paths": paths.distribution(), "pbo": pbo(in_sample, out_sample),
            "n_splits": geometry.n_splits,
            "picked": {str(n): picks.count(n) for n in GRID}}
