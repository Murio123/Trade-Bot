"""FWD-1 calculator: it must do what reports/forward/SPEC.md says, no more.

Written before any production data existed in the research environment —
every row here is synthetic. The rules under test are the frozen ones:
population, one position per profile, net R, the clustered interval, the
verdict thresholds.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from bot import export
from tools import forward_verdict as fv

T0 = datetime(2026, 7, 6, 0, 1, tzinfo=timezone.utc)   # a Monday
OLD = "2026-07-stage9-1"


def _fc(i, when, *, profile="SWING", direction="long", status="ENTER",
        version=OLD, price=100.0, stop=95.0, tps=(105.0, 110.0), score=9.0):
    if direction == "short":
        stop, tps = 2 * price - stop, tuple(2 * price - t for t in tps)
    return {"id": i, "analysis_type": profile, "analysis_status": status,
            "candidate_direction": direction, "decision_time": when,
            "stop_loss": stop, "take_profit_levels": list(tps),
            "executable_price_at_decision": price, "signal_close_price": price,
            "long_score": score, "short_score": 1.0, "market_regime": "range",
            "strategy_version": version}


def _out(i, *, tp1=False, tp2=False, stop=False, r72=0.0, resolved=True, ref=100.0):
    return {"forecast_id": i, "reference_price": ref, "return_72h": r72,
            "tp1_hit": tp1, "tp2_hit": tp2, "stop_hit": stop, "resolved": resolved}


def _klines(start, hours, touch=None):
    """Flat hourly candles at 100; `touch` = {hour_index: (high, low)}."""
    opens = pd.to_datetime([start + timedelta(hours=h) for h in range(hours)], utc=True)
    highs, lows = [100.5] * hours, [99.5] * hours
    for idx, (high, low) in (touch or {}).items():
        highs[idx], lows[idx] = high, low
    return pd.DataFrame({"open_time": opens, "close_time": opens + pd.Timedelta(hours=1),
                         "high": highs, "low": lows, "close": 100.0})


FLAT = _klines(T0.replace(minute=0) - timedelta(hours=5), 24 * 400)


# --- population ------------------------------------------------------------

def test_only_resolved_enter_rows_of_the_three_profiles_count():
    forecasts = [
        _fc(1, T0), _fc(2, T0, status="WAIT"), _fc(3, T0, profile="BOUNCE"),
        _fc(4, T0, version="2026-12-audit-1"), _fc(5, T0), _fc(6, T0, stop=100.0),
        _fc(7, T0, direction=None)]
    outcomes = {i: _out(i, stop=True) for i in (1, 2, 3, 4, 6, 7)}
    outcomes[5] = _out(5, resolved=False)
    kept, dropped = fv.candidates(forecasts, outcomes)
    assert [k["id"] for k in kept] == [1]
    assert dropped == {"none_not_enter": 1, "profile_bounce": 1,
                       "other_engine_version": 1, "none_unresolved": 1,
                       "none_zero_risk": 1, "none_no_direction": 1}


def test_the_new_engine_is_evaluated_separately():
    forecasts = [_fc(1, T0), _fc(2, T0, version="2026-12-audit-1")]
    outcomes = {1: _out(1, stop=True), 2: _out(2, stop=True)}
    assert [k["id"] for k in fv.candidates(forecasts, outcomes, new_engine=True)[0]] == [2]


def test_exit_is_the_candle_that_touched_the_level_stop_first():
    start = T0.replace(minute=0)
    kl = _klines(start, 100, {0: (100.5, 90.0), 3: (111.0, 94.0), 7: (111.0, 99.0)})
    trade = _fc(1, start + timedelta(minutes=61))
    when, covered = fv.exit_time(trade, kl)
    # Candle 0 closed before the decision; candle 3 has both — the stop wins.
    assert when == pd.Timestamp(start + timedelta(hours=4)) and covered


def test_exit_defaults_to_72h_and_says_when_candles_are_missing():
    trade = _fc(1, T0)
    when, covered = fv.exit_time(trade, FLAT)
    assert when == pd.Timestamp(T0) + fv.HORIZON and covered
    assert fv.exit_time(trade, pd.DataFrame()) == (pd.Timestamp(T0) + fv.HORIZON, False)
    assert fv.exit_time(trade, _klines(T0.replace(minute=0), 10))[1] is False


def test_one_position_per_profile_but_profiles_are_independent():
    def row(i, hours, profile="SWING", held=10):
        when = pd.Timestamp(T0 + timedelta(hours=hours))
        return {"id": i, "analysis_type": profile, "decision_time": when,
                "exit_time": when + timedelta(hours=held)}
    rows = [row(1, 0), row(2, 4), row(3, 8), row(4, 10), row(5, 4, "POSITIONAL")]
    assert [r["id"] for r in fv.one_position_per_profile(rows)] == [1, 5, 4]


# --- metric ----------------------------------------------------------------

def test_net_r_charges_fees_slippage_and_marks_missing_funding():
    trade = {**_fc(1, pd.Timestamp(T0)), "reference_price": 100.0, "gross_r": 2.0,
             "exit_time": pd.Timestamp(T0) + timedelta(hours=24)}
    out = fv.net_r(trade, None)
    assert out["transaction_r"] == pytest.approx(0.13 / 100 * 100 / 5)
    assert out["net_r"] == pytest.approx(2.0 - 0.026)
    assert out["funding_modelled"] is False and out["funding_r"] is None


def test_net_r_charges_realised_funding_when_the_series_covers_the_hold():
    start_ms = int((T0 - timedelta(days=2)).replace(hour=0, minute=0).timestamp() * 1000)
    series = fv.load_funding(
        [{"funding_time": str(start_ms + 8 * 3_600_000 * i), "funding_rate": "0.0001"}
         for i in range(30)], "BTCUSDT", "binance")
    trade = {**_fc(1, pd.Timestamp(T0)), "reference_price": 100.0, "gross_r": 2.0,
             "exit_time": pd.Timestamp(T0) + timedelta(hours=24)}
    out = fv.net_r(trade, series)
    assert out["funding_modelled"] is True
    assert out["funding_r"] == pytest.approx(3 * 0.01 / 100 * 100 / 5)
    assert out["net_r"] == pytest.approx(2.0 - 0.026 - 0.006)


# --- interval and verdict --------------------------------------------------

def test_interval_resamples_weeks_not_trades():
    # One lucky week of 20 identical winners among weeks of single losers: a
    # per-trade interval would be tight around +; whole-week resampling is not.
    values = [1.0] * 20 + [-1.0] * 6
    clusters = ["w0"] * 20 + [f"w{i}" for i in range(1, 7)]
    low, high = fv.cluster_bootstrap_ci(values, clusters, resamples=4000)
    assert low == -1.0 and high > 0.5
    assert fv.cluster_bootstrap_ci(values, clusters, resamples=4000) == (low, high)
    assert fv.cluster_bootstrap_ci([1.0, 2.0], ["w", "w"]) is None


@pytest.mark.parametrize("n, interval, expected", [
    (29, (0.2, 0.9), fv.INSUFFICIENT_DATA),
    (30, None, fv.INSUFFICIENT_DATA),
    (30, (0.01, 0.9), fv.EDGE_SUPPORTED),
    (30, (0.0, 0.9), fv.NOT_PROVEN),
    (300, (-0.2, 0.3), fv.NOT_PROVEN),
    (300, (-0.5, 0.0), fv.NEGATIVE),
    (300, (-0.5, -0.1), fv.NEGATIVE),
])
def test_verdict_thresholds(n, interval, expected):
    assert fv.verdict(n, interval) == expected


def _population(n, win_every, start=T0):
    """n non-overlapping swing trades, four days apart; every k-th hits TP2."""
    forecasts, outcomes = [], {}
    for i in range(n):
        when = pd.Timestamp(start + timedelta(days=4 * i))
        forecasts.append(_fc(i + 1, when))
        win = win_every and i % win_every == 0
        outcomes[i + 1] = _out(i + 1, tp1=bool(win), tp2=bool(win), stop=not win)
    return forecasts, outcomes


def test_a_real_edge_is_supported_and_a_coin_flip_is_not():
    edge = fv.evaluate(*_population(60, 2), FLAT, None)      # +2R half the time
    assert edge["verdict"] == fv.EDGE_SUPPORTED and edge["primary"]["n"] == 60
    assert edge["primary"]["mean_net_r"] == pytest.approx(0.5 - 0.026)
    flat = fv.evaluate(*_population(60, 3), FLAT, None)      # 2R one time in three
    assert flat["verdict"] == fv.NOT_PROVEN
    assert flat["primary"]["ci"][0] < 0 < flat["primary"]["ci"][1]
    losing = fv.evaluate(*_population(60, 0), FLAT, None)
    assert losing["verdict"] == fv.NEGATIVE
    assert fv.evaluate(*_population(20, 2), FLAT, None)["verdict"] == fv.INSUFFICIENT_DATA


def test_repeats_of_one_setup_do_not_inflate_the_sample():
    forecasts, outcomes = _population(40, 2)
    extra = []
    for fc in list(forecasts):           # the same setup re-fires on the next candles
        for k in (1, 2):
            clone = {**fc, "id": fc["id"] * 1000 + k,
                     "decision_time": fc["decision_time"] + timedelta(hours=4 * k)}
            extra.append(clone)
            outcomes[clone["id"]] = dict(outcomes[fc["id"]], forecast_id=clone["id"])
    result = fv.evaluate(forecasts + extra, outcomes, FLAT, None)
    assert result["candidates"] == 120 and result["primary"]["n"] == 40
    assert result["overlapping_dropped"] == 80
    assert result["descriptive"]["without_one_position_rule"]["n"] == 120


def test_missing_funding_on_most_trades_is_flagged():
    result = fv.evaluate(*_population(40, 2), FLAT, None)
    assert result["unfunded_trades"] == 40 and result["funding_not_accounted"]


# --- end to end on an export directory -------------------------------------

def _write_export(tmp_path, forecasts, outcomes, klines=FLAT):
    def dump(files):
        for item in files:
            (tmp_path / item.name).write_bytes(item.data)

    db_files = (export.pack("forecasts", forecasts)
                + export.pack("forecast_outcomes", list(outcomes.values())))
    dump(db_files + [export.build_manifest("db", db_files)])
    market = export.pack("klines_bybit_BTCUSDT_1h", export.kline_rows(klines), None,
                         {"venue": "bybit", "symbol": "BTCUSDT", "timeframe": "1h"})
    dump(market + [export.build_manifest("market", market)])
    return str(tmp_path)


def test_runs_from_what_the_bot_exports_and_records_the_trial(tmp_path, monkeypatch):
    forecasts, outcomes = _population(40, 2)
    for fc in forecasts:                      # as the database would hold them
        fc["decision_time"] = fc["decision_time"].to_pydatetime()
    (tmp_path / "in").mkdir()
    directory = _write_export(tmp_path / "in", forecasts, outcomes)
    registry = str(tmp_path / "trials.jsonl")

    result = fv.run(directory, registry)
    assert result["old_engine"]["verdict"] == fv.EDGE_SUPPORTED
    assert result["old_engine"]["primary"]["n"] == 40
    assert result["klines_venue"] == "bybit" and result["funding_venue"] is None
    assert result["spec_sha256"] == fv.sha256_file(fv.SPEC_PATH)

    lines = [json.loads(l) for l in open(registry, encoding="utf-8")]
    assert [l["kind"] for l in lines] == ["declaration", "execution"]
    assert lines[1]["outcome_summary"]["verdict"] == fv.EDGE_SUPPORTED

    again = fv.run(directory, registry)       # a re-run replays, never redeclares
    assert again["trial_id"] == result["trial_id"]
    assert sum(json.loads(l)["kind"] == "declaration"
               for l in open(registry, encoding="utf-8")) == 1

    report = fv.format_report(result)
    assert "**Вердикт: `EDGE_SUPPORTED`**" in report
    assert "Funding не учтён" in report and "forecasts.csv.gz" in report


def test_a_file_that_differs_from_its_manifest_stops_the_run(tmp_path):
    (tmp_path / "in").mkdir()
    directory = _write_export(tmp_path / "in", *_population(5, 2))
    path = os.path.join(directory, "forecasts.csv.gz")
    with open(path, "ab") as fh:
        fh.write(b"tampered")
    with pytest.raises(fv.InputError, match="does not match the manifest"):
        fv.run(directory, str(tmp_path / "trials.jsonl"))
    assert not os.path.exists(tmp_path / "trials.jsonl")


def test_no_manifest_no_analysis(tmp_path):
    with pytest.raises(fv.InputError):
        fv.verified_files(str(tmp_path))
