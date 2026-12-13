"""PT-1 verdict calculator, on a simulated bot and synthetic candles only.

Written before the first paper decision existed. The simulated bot below uses
the real engine, the real memory store and the real export, so what the
calculator reads here has the shape of what `/export` will send.
"""
from __future__ import annotations

import asyncio
import os
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from bot import export
from database import Database
from paper import engine
from tools import paper_verdict as pv

UTC = timezone.utc
START = datetime(2025, 1, 1, tzinfo=UTC)
WARMUP = 400


def candles(log_returns: np.ndarray) -> list[dict]:
    """Daily candles that open where the previous day closed."""
    closes = 1000.0 * np.exp(np.cumsum(log_returns))
    opens = np.concatenate(([1000.0], closes[:-1]))
    out = []
    for i, (o, c) in enumerate(zip(opens, closes)):
        t = START + timedelta(days=i)
        out.append({"open_time": t, "close_time": t + timedelta(days=1),
                    "open": float(o), "high": float(max(o, c)),
                    "low": float(min(o, c)), "close": float(c), "volume": 1.0})
    return out


def simulate(bars: list[dict], days: int, *, skip=(), late=(), slip=None,
             flip=()) -> list[dict]:
    """The bot's ledger for `days` days starting right after the warm-up."""
    closes = np.array([b["close"] for b in bars])
    stamps = [b["open_time"].date() for b in bars]
    rows, prev = [], None
    for k in range(days):
        t = WARMUP + k                                   # the day that closed
        if k in skip:
            continue
        decision = engine.decide(stamps[:t + 1], closes[:t + 1])
        price = bars[t + 1]["open"] * (1.0 + (slip(k) if slip else 0.0))
        now = bars[t + 1]["open_time"] + (timedelta(hours=9) if k in late
                                          else timedelta(minutes=5))
        prev = engine.build_row(decision, prev, price, "bybit", now, "BTCUSDT")
        if k in flip:
            prev = {**prev, "state": 1 - prev["state"]}
        rows.append(prev)
    return rows


def write_export(tmp_path, rows: list[dict], bars: list[dict]) -> str:
    store = Database(dsn=None)
    for row in rows:
        asyncio.run(store.insert_paper_decision(row))
    files = asyncio.run(export.export_db(store))
    klines = export.pack("klines_bybit_BTCUSDT_1d", bars, None,
                         {"venue": "bybit", "symbol": "BTCUSDT", "timeframe": "1d"})
    files += klines + [export.build_manifest("market", klines)]
    for f in files:
        with open(os.path.join(tmp_path, f.name), "wb") as fh:
            fh.write(f.data)
    return str(tmp_path)


def rising(seed=1, n=WARMUP + 185):
    rng = np.random.default_rng(seed)
    return candles(0.004 + rng.normal(0, 0.008, n))


def crashing(seed=2, n=WARMUP + 185):
    rng = np.random.default_rng(seed)
    drift = np.concatenate((np.full(WARMUP + 20, 0.004), np.full(n - WARMUP - 20, -0.006)))
    return candles(drift + rng.normal(0, 0.008, n))


# --- whole runs --------------------------------------------------------------

def test_a_clean_record_in_a_rising_market_passes(tmp_path):
    bars = rising()
    res = pv.run(write_export(tmp_path, simulate(bars, 180), bars))
    assert res["verdict"] == pv.PT_PASS
    assert res["rows"] == 180 and res["P1"]["on_time_share"] == 1.0
    assert res["P1"]["state_mismatches"] == 0
    assert res["P4"]["gap"] == pytest.approx(0.0, abs=1e-12)
    assert res["equity_gap"] < 1e-9
    assert res["accounts"]["hold"]["total_return"] > 0
    assert res["candle_venue"] == "bybit"
    report = pv.format_report(res, notes="## Заметки\nтекст")
    assert "## Вердикт: `PT_PASS`" in report and "доходность он не" in report
    assert report.rstrip().endswith("текст")


def test_in_a_crash_the_rule_is_asked_to_halve_the_drawdown(tmp_path):
    bars = crashing()
    res = pv.run(write_export(tmp_path, simulate(bars, 180), bars))
    assert res["accounts"]["hold"]["total_return"] < -0.4
    assert res["P2"]["ratio_asked"] is True and res["P2"]["passed"] is True
    assert res["P3"]["passed"] is True                    # lost less than holding
    assert res["verdict"] == pv.PT_PASS


def test_before_day_180_there_is_no_verdict(tmp_path):
    bars = rising()[:WARMUP + 120]
    res = pv.run(write_export(tmp_path, simulate(bars, 100), bars))
    assert res["verdict"] == pv.NOT_FINISHED and "P1" not in res
    assert "вердикта нет" in pv.format_report(res)


def test_rows_after_day_180_do_not_count(tmp_path):
    bars = rising(n=WARMUP + 215)
    res = pv.run(write_export(tmp_path, simulate(bars, 210), bars))
    assert res["rows"] == 180 and res["verdict"] == pv.PT_PASS


def test_too_many_missed_days_void_the_record(tmp_path):
    bars = rising()
    rows = simulate(bars, 180, skip=set(range(50, 60)))
    res = pv.run(write_export(tmp_path, rows, bars))
    assert res["P1"]["rows"] == 170 and res["P1"]["passed"] is False
    assert res["verdict"] == pv.PT_INVALID


def test_too_many_late_decisions_void_the_record(tmp_path):
    bars = rising()
    rows = simulate(bars, 180, late=set(range(0, 180, 10)))        # 10% late
    res = pv.run(write_export(tmp_path, rows, bars))
    assert res["P1"]["on_time_share"] == pytest.approx(0.9)
    assert res["verdict"] == pv.PT_INVALID


def test_states_that_the_candles_do_not_support_void_the_record(tmp_path):
    bars = rising()
    os.makedirs(tmp_path / "a")
    ok = pv.run(write_export(tmp_path / "a", simulate(bars, 180, flip={5, 90}), bars))
    assert ok["P1"]["state_mismatches"] == 2 and ok["P1"]["passed"] is True
    os.makedirs(tmp_path / "b")
    bad = pv.run(write_export(tmp_path / "b", simulate(bars, 180, flip={5, 90, 91}), bars))
    assert bad["P1"]["state_mismatches"] == 3 and bad["P1"]["passed"] is False
    assert bad["P1"]["mismatched_days"][0] == simulate(bars, 6)[5]["decision_day"].isoformat()


def test_prices_far_from_the_open_void_the_record(tmp_path):
    bars = rising()
    rows = simulate(bars, 180, slip=lambda k: 0.04 if k == 0 else 0.0)
    res = pv.run(write_export(tmp_path, rows, bars))
    if rows[0]["weight"] == 0.0:
        pytest.skip("the simulated record starts out of the market")
    assert res["P4"]["gap"] > pv.MAX_EXECUTION_GAP and res["P4"]["passed"] is False
    assert res["verdict"] == pv.PT_INVALID


def test_a_tampered_file_is_refused(tmp_path):
    bars = rising()
    directory = write_export(tmp_path, simulate(bars, 180), bars)
    path = os.path.join(directory, "paper_decisions.csv.gz")
    with open(path, "ab") as fh:
        fh.write(b"\0")
    with pytest.raises(pv.InputError):
        pv.run(directory)


def test_missing_daily_candles_are_an_input_error(tmp_path):
    bars = rising()
    directory = write_export(tmp_path, simulate(bars, 180), bars)
    os.remove(os.path.join(directory, "manifest_market.json"))
    with pytest.raises(pv.InputError):
        pv.run(directory)


# --- the criteria, one at a time ----------------------------------------------

def test_the_verdict_table_is_the_one_in_the_specification():
    assert pv.verdict(True, True, True, True) == pv.PT_PASS
    assert pv.verdict(True, False, True, True) == pv.PT_FAIL
    assert pv.verdict(True, True, False, True) == pv.PT_FAIL
    assert pv.verdict(False, True, True, True) == pv.PT_INVALID
    assert pv.verdict(True, True, True, False) == pv.PT_INVALID
    assert pv.verdict(False, False, True, False) == pv.PT_FAIL    # failure first
    with open(pv.SPEC_PATH, encoding="utf-8") as fh:
        spec = fh.read()
    assert "не меньше чем за 171 день из 180" in spec and pv.MIN_ROWS == 171
    assert "не меньше 95% строк" in spec and pv.MIN_ON_TIME_SHARE == 0.95
    assert "не больше чем в 2 днях" in spec and pv.MAX_STATE_MISMATCHES == 2
    assert "≥ 20%" in spec and pv.HOLD_DRAWDOWN_FLOOR == 0.20
    assert "≤ 0.5 × просадки" in spec and pv.DRAWDOWN_RATIO == 0.5
    assert "на 1 процентный пункт" in spec and pv.MAX_EXECUTION_GAP == 0.01


def _acc(paper, hold, paper_dd=0.05, hold_dd=0.10):
    return {"paper": {"total_return": paper, "max_drawdown": paper_dd},
            "hold": {"total_return": hold, "max_drawdown": hold_dd}}


def test_result_is_judged_against_doing_nothing():
    assert pv.result(_acc(0.02, 0.30))["passed"] is True      # up market: be up
    assert pv.result(_acc(-0.01, 0.30))["passed"] is False
    assert pv.result(_acc(-0.05, -0.20))["passed"] is True    # down: lose less
    assert pv.result(_acc(-0.25, -0.20))["passed"] is False
    assert pv.result(_acc(0.0, 0.0))["passed"] is False


def test_risk_asks_for_half_the_drawdown_only_when_there_was_one():
    rows = [{"stopped": False}]
    assert pv.risk(rows, _acc(0, 0, 0.15, 0.19))["passed"] is True     # not asked
    assert pv.risk(rows, _acc(0, 0, 0.10, 0.20))["passed"] is True
    assert pv.risk(rows, _acc(0, 0, 0.11, 0.20))["passed"] is False
    assert pv.risk(rows, _acc(0, 0, 0.31, 0.70))["passed"] is False    # kill level
    assert pv.risk([{"stopped": True}], _acc(0, 0, 0.01, 0.02))["passed"] is False


def test_a_stopped_account_fails_without_waiting_for_day_180(tmp_path):
    bars = crashing()[:WARMUP + 60]
    rows = simulate(bars, 40)
    rows[-1] = {**rows[-1], "stopped": True, "weight": 0.0}
    res = pv.run(write_export(tmp_path, rows, bars))
    assert res["verdict"] == pv.PT_FAIL and res["P2"]["killed"] is True
