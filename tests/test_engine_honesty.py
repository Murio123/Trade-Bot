"""The engine and its backtest must not claim more than they measured.

Pins the December 2026 audit fixes that change what the cascade decides
(hence the STRATEGY_VERSION bump) and what /backtest is allowed to say.
"""
from __future__ import annotations

import pandas as pd
import pytest

import backtest
import config
from analyzer.indicators import _candle_direction
from pipeline import required_timeframes
from signal_engine.confluence import calculate_confluence_score
from signal_engine.no_trade_gate import missing_invalidation
from signal_engine.profiles import PROFILES, get_profile


# --- every timeframe a profile declares is actually loaded ------------------

@pytest.mark.parametrize("name", sorted(PROFILES))
def test_all_declared_timeframes_are_fetched(name):
    profile = get_profile(name)
    fetched = set(required_timeframes(profile))
    declared = {profile["entry"], profile["htf"], profile["stop_tf"],
                *profile["mtf"], *profile["zone_tfs"]}
    assert declared <= fetched, f"{name}: not fetched: {declared - fetched}"


def test_swing_and_intraday_get_the_zone_timeframes_they_advertise():
    # These two were documented as "12H + 6H" and "4H + 2H + 1H" and silently
    # ran without 6H and 2H: the frames were never requested.
    assert "6h" in required_timeframes(get_profile("swing"))
    assert "2h" in required_timeframes(get_profile("intraday"))


def test_strategy_version_marks_the_engine_change():
    assert config.STRATEGY_VERSION != "2026-07-stage9-1"


# --- volume confirms a direction, not both ---------------------------------

def _volume_points(candle, direction):
    data = {"volume": 300.0, "avg_volume": 100.0, "candle_direction": candle}
    _, scores, reasons = calculate_confluence_score(data, direction)
    return scores["volume"], any("Объём" in r for r in reasons)


@pytest.mark.parametrize("candle, long_pts, short_pts", [
    (1, 1, 0), (-1, 0, 1), (0, 0, 0), (None, 0, 0)])
def test_volume_spike_scores_only_the_side_the_candle_closed_to(
        candle, long_pts, short_pts):
    assert _volume_points(candle, "long") == (long_pts, bool(long_pts))
    assert _volume_points(candle, "short") == (short_pts, bool(short_pts))


def test_ordinary_volume_scores_nothing():
    data = {"volume": 120.0, "avg_volume": 100.0, "candle_direction": 1}
    assert calculate_confluence_score(data, "long")[1]["volume"] == 0


def test_candle_direction():
    df = pd.DataFrame({"open": [10.0, 10.0, 10.0], "close": [11.0, 9.0, 10.0]})
    assert [_candle_direction(df, i) for i in range(3)] == [1, -1, 0]
    assert _candle_direction(df[["close"]]) is None


# --- an invalidation level has to be able to invalidate --------------------

def test_invalidation_must_sit_on_the_losing_side():
    assert missing_invalidation(95.0, 95.0, 100.0, "long") is None
    assert missing_invalidation(105.0, 105.0, 100.0, "short") is None
    # Zero ATR on a data glitch puts the stop on the entry.
    assert "нечем опровергнуть" in missing_invalidation(100.0, 100.0, 100.0, "long")
    assert missing_invalidation(105.0, 105.0, 100.0, "long") is not None
    assert missing_invalidation(95.0, 95.0, 100.0, "short") is not None


def test_invalidation_gate_keeps_its_old_contract_without_price():
    assert missing_invalidation(None, None) == "нет стоп-лосса"
    assert missing_invalidation(95.0, 95.0) is None


# --- /backtest: one position at a time, and no verdict it cannot carry ------

def _setup(idx, exit_idx, r=1.0, score=8):
    return {"idx": idx, "exit_idx": exit_idx, "score": score, "r": r,
            "outcome": "win" if r > 0 else "loss"}


def test_no_trade_is_taken_while_the_previous_one_is_open():
    setups = [_setup(0, 10), _setup(3, 12), _setup(7, 20), _setup(10, 15)]
    row = backtest._aggregate(setups, threshold=8, cooldown_bars=1)
    # 3 and 7 fall inside the first trade; 10 is its exit bar and may open.
    assert row["trades"] == 2 and row["total_r"] == 2.0


def test_cooldown_still_applies_between_closed_trades():
    setups = [_setup(0, 1), _setup(2, 3), _setup(6, 7)]
    assert backtest._aggregate(setups, 8, cooldown_bars=4)["trades"] == 2


def test_aggregate_reports_an_interval():
    setups = [_setup(i * 10, i * 10 + 1, r) for i, r in
              enumerate([2.0, -1.0, 2.0, -1.0, -1.0, 2.0])]
    row = backtest._aggregate(setups, 8, cooldown_bars=1)
    assert row["avg_r"] == pytest.approx(0.5)
    assert row["ci_low"] < 0 < row["ci_high"]
    assert backtest._aggregate(setups[:1], 8, 1)["ci_low"] is None


def _report(setups, profile="swing"):
    return backtest._report(setups, get_profile(profile), 1, 1200)


def test_small_sample_gets_no_best_threshold_and_no_projection():
    # 20 straight winners: the old report named a best threshold and a %/month.
    text = _report([_setup(i * 10, i * 10 + 1, 2.0) for i in range(20)])
    assert "Вывод сделать нельзя: максимум 20 сделок" in text
    assert "Проекция" not in text and "Лучший результат" not in text


def test_large_sample_without_an_edge_says_so():
    setups = [_setup(i * 10, i * 10 + 1, 2.0 if i % 3 == 0 else -1.0)
              for i in range(150)]
    text = _report(setups)
    assert "Преимущество не показано" in text and "Проекция" not in text


def test_only_a_large_sample_with_a_positive_interval_is_projected():
    setups = [_setup(i * 10, i * 10 + 1, 2.0 if i % 2 == 0 else -1.0)
              for i in range(150)]
    text = _report(setups)
    assert "интервал выше нуля" in text and "Проекция" in text
    assert "даже лучший из них завышен" in text


def test_intraday_report_admits_the_regime_mismatch():
    setups = [_setup(i * 10, i * 10 + 1, 2.0) for i in range(5)]
    assert "всегда «диапазон»" in _report(setups, "intraday")
    assert "всегда «диапазон»" not in _report(setups, "swing")
