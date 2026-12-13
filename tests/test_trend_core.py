"""H3: the trend rule's arithmetic, checked on series whose answer is known.

Synthetic prices only. These tests were written, and passed, before any real
price series was loaded: `reports/h3/SPEC.md` fixes the rules, and the code
that executes them must not be shaped by the result it produces.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os

import numpy as np
import pytest

from tools import h3_evaluate as ev
from tools import trend_core as tc

DAY = 86_400
START = int(np.datetime64("2017-08-17", "s").astype(np.int64))


def bars_from_closes(closes, start: int = START) -> tc.Bars:
    c = np.asarray(closes, dtype=float)
    o = np.concatenate([[c[0]], c[:-1]])
    t = start + DAY * np.arange(c.size)
    return tc.make_bars(t, o, np.maximum(o, c), np.minimum(o, c), c)


def regime_closes(n: int, seed: int, drift: float = 0.004, noise: float = 0.01) -> np.ndarray:
    """Long bull and bear stretches: a market a trend rule should handle.

    Stretch lengths are irregular on purpose. A strictly periodic market
    repeats itself under rotation, so the shift control would find the same
    alignment at every multiple of the period and call real timing chance.
    """
    rng = np.random.default_rng(seed)
    sign = np.empty(n)
    i, s = 0, 1.0
    while i < n:
        length = int(rng.integers(80, 400))
        sign[i:i + length] = s
        i, s = i + length, -s
    return 1000.0 * np.exp(np.cumsum(sign * drift + rng.normal(0, noise, n)))


def random_walk(n: int, seed: int, noise: float = 0.03) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return 1000.0 * np.exp(np.cumsum(rng.normal(0, noise, n)))


# --- the frozen constants are the ones in the specification ----------------

def test_constants_are_the_ones_the_specification_states():
    with open(ev.SPEC_PATH, encoding="utf-8") as fh:
        spec = fh.read()
    assert "N ∈ {50, 100, 200}" in spec and tc.GRID == (50, 100, 200)
    assert "N = 100" in spec and tc.PRIMARY_N == 100
    assert "0.115%" in spec and tc.COST_PER_SIDE == pytest.approx(0.00115)
    assert "cost = 0.00115" in spec
    assert "2025-06-01" in spec and tc.HOLDOUT_START == "2025-06-01"
    assert "первые 200 свечей" in spec and tc.WARMUP_BARS == 200
    assert "блок 20 дней, 10 000 повторов, seed 20261213" in spec
    assert (tc.BOOTSTRAP_BLOCK, tc.BOOTSTRAP_RESAMPLES, tc.BOOTSTRAP_SEED) == (
        20, 10_000, 20261213)
    assert "`n_trials = 3`" in spec and tc.N_TRIALS == 3
    assert "от 30 до `n − 30`" in spec and tc.SHIFT_MIN_DAYS == 30
    assert "8 групп, 2 тестовые, эмбарго 5 дней" in spec
    assert (tc.CPCV_GROUPS, tc.CPCV_TEST_GROUPS, tc.CPCV_EMBARGO) == (8, 2, 5)


# --- the rule --------------------------------------------------------------

def test_state_compares_the_close_with_a_mean_that_includes_it():
    state = tc.sma_state([1, 2, 3, 4, 3, 2, 5], 3)
    # means from day 2: 2, 3, 10/3, 3, 10/3
    assert state.tolist() == [0, 0, 1, 1, 0, 0, 1]


def test_state_is_flat_until_the_mean_exists():
    assert tc.sma_state([5, 6, 7], 5).tolist() == [0, 0, 0]
    assert tc.sma_state(np.arange(1, 11), 4)[:3].tolist() == [0, 0, 0]


def test_a_close_equal_to_its_mean_is_not_above_it():
    assert tc.sma_state([2, 2, 2, 2], 2).tolist() == [0, 0, 0, 0]


def test_the_position_is_yesterdays_state():
    assert tc.positions(np.array([0, 1, 1, 0, 1.0])).tolist() == [0, 0, 1, 1, 0]
    assert tc.positions(np.array([0, 1, 1, 0, 1.0]), delay=2).tolist() == [0, 0, 0, 1, 1]
    with pytest.raises(ValueError):
        tc.positions(np.array([1.0, 0.0]), delay=0)


def test_no_position_depends_on_a_later_close():
    closes = random_walk(400, seed=1)
    base = tc.positions(tc.sma_state(closes, 50))
    changed = closes.copy()
    changed[300:] *= 3.0
    after = tc.positions(tc.sma_state(changed, 50))
    assert np.array_equal(base[:301], after[:301])


def test_returns_run_from_open_to_next_open():
    r = tc.open_returns(np.array([100.0, 110.0, 99.0]))
    assert r[0] == pytest.approx(0.10) and r[1] == pytest.approx(-0.10)
    assert np.isnan(r[2])


def test_costs_are_charged_once_per_change_of_position():
    pos = np.array([0, 1, 1, 0, 0, 1.0])
    r = np.array([0.01, 0.02, -0.01, 0.03, 0.0, 0.05])
    net = tc.net_returns(pos, r, cost=0.001)
    assert net.tolist() == pytest.approx(
        [0.0, 0.02 - 0.001, -0.01, 0.0 - 0.001, 0.0, 0.05 - 0.001])


def test_a_position_carried_into_the_segment_is_not_charged_again():
    pos, r = np.array([1.0, 1.0]), np.array([0.01, 0.01])
    assert tc.net_returns(pos, r, 0.001, prev_pos=1.0).tolist() == pytest.approx([0.01, 0.01])
    assert tc.net_returns(pos, r, 0.001, prev_pos=0.0)[0] == pytest.approx(0.009)


def test_holding_pays_for_one_purchase():
    hold = tc.hold_returns(np.array([0.01, -0.02, 0.03]), cost=0.001)
    assert hold.tolist() == pytest.approx([0.009, -0.02, 0.03])


def test_a_known_trend_gives_a_known_result():
    # 5 flat days, 10 days of +1, then 10 days of −1: N=3 enters once, exits once.
    closes = np.concatenate([np.full(5, 100.0), 100.0 + np.arange(1, 11),
                             110.0 - np.arange(1, 11)])
    bars = bars_from_closes(closes)
    pos = tc.positions(tc.sma_state(bars.c, 3))
    r = tc.open_returns(bars.o)[:-1]
    net = tc.net_returns(pos[:-1], r, cost=0.001)
    held = np.flatnonzero(pos[:-1] > 0)
    # First close above its 3-day mean is day 5 (101); held from the open of day 6.
    assert held[0] == 6
    # First close below its mean is day 15 (109); out from the open of day 16.
    assert held[-1] == 15
    expected = (bars.o[16] / bars.o[6]) * (1 - 0.001) ** 2 - 1
    assert tc.total_return(net) == pytest.approx(expected, rel=1e-3)
    assert tc.round_trips(pos[:-1]) == 1


def test_drawdown_is_measured_from_the_running_peak():
    assert tc.max_drawdown(np.array([0.10, -0.50, 0.20])) == pytest.approx(0.50)
    assert tc.max_drawdown(np.array([-0.10, -0.10])) == pytest.approx(0.19)
    assert tc.max_drawdown(np.array([0.01, 0.02])) == 0.0


# --- the series ------------------------------------------------------------

def test_a_gap_in_the_daily_grid_is_refused():
    t = START + DAY * np.array([0, 1, 3, 4])
    with pytest.raises(tc.SeriesError, match="exactly one day"):
        tc.make_bars(t, [1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1])


def test_a_duplicate_day_is_refused():
    t = START + DAY * np.array([0, 1, 1, 2])
    with pytest.raises(tc.SeriesError):
        tc.make_bars(t, [1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1])


def test_bars_that_do_not_start_at_midnight_utc_are_refused():
    t = START + 3600 + DAY * np.arange(3)
    with pytest.raises(tc.SeriesError, match="00:00 UTC"):
        tc.make_bars(t, [1, 1, 1], [1, 1, 1], [1, 1, 1], [1, 1, 1])


def test_an_impossible_candle_is_refused():
    t = START + DAY * np.arange(2)
    with pytest.raises(tc.SeriesError, match="high/low"):
        tc.make_bars(t, [10, 10], [9, 10], [9, 10], [10, 10])
    with pytest.raises(tc.SeriesError, match="non-positive"):
        tc.make_bars(t, [10, 0], [10, 10], [10, 0], [10, 10])


def test_history_ends_the_day_before_the_seal_and_the_seal_starts_on_it():
    bars = bars_from_closes(random_walk(3400, seed=2))
    lo, hi = tc.history_bounds(bars)
    assert lo == 200
    assert ev._day(bars.t[hi - 1]) == "2025-05-31"
    h_lo, h_hi = tc.holdout_bounds(bars)
    assert ev._day(bars.t[h_lo]) == "2025-06-01" and h_lo == hi
    assert h_hi == len(bars) - 1


def test_a_series_too_short_for_the_history_is_refused():
    with pytest.raises(tc.SeriesError, match="history segment is empty"):
        tc.history_bounds(bars_from_closes(random_walk(230, seed=3)))


def test_the_history_segment_does_not_read_sealed_closes():
    closes = random_walk(3400, seed=4)
    bars = bars_from_closes(closes)
    lo, hi = tc.history_bounds(bars)
    tampered = closes.copy()
    tampered[hi:] *= 5.0          # every sealed close, and nothing before
    other = bars_from_closes(tampered)
    a, b = tc.build_segment(bars, lo, hi), tc.build_segment(other, lo, hi)
    for n in tc.GRID:
        assert np.array_equal(a.pos[n], b.pos[n])
        # Only the last day's return touches the first sealed open, which is
        # the previous close and therefore unchanged.
        assert np.allclose(a.net[n], b.net[n])


def test_a_segment_equals_the_same_days_cut_from_one_long_run():
    bars = bars_from_closes(random_walk(1200, seed=5))
    seg = tc.build_segment(bars, 400, 900)
    for n in tc.GRID:
        full = tc.positions(tc.sma_state(bars.c, n))
        assert np.array_equal(seg.pos[n], full[400:900])
        assert seg.prev_pos[n] == full[399]
    assert np.allclose(seg.r, tc.open_returns(bars.o)[400:900])


# --- the shift control -----------------------------------------------------

def test_shift_control_finds_timing_that_is_really_there():
    rng = np.random.default_rng(6)
    r = rng.normal(0, 0.02, 800)
    pos = np.zeros(800)
    pos[200:400] = 1.0
    r[200:400] += 0.01            # the held stretch is the good one
    out = tc.shift_control(pos, r)
    assert out["p_value"] <= 0.05
    assert out["n_shifts"] == 800 - 2 * 30 + 1


def test_shift_control_does_not_find_timing_in_noise():
    hits = 0
    for seed in range(60):
        closes = random_walk(1500, seed=100 + seed)
        bars = bars_from_closes(closes)
        seg = tc.build_segment(bars, 200, 1499, grid=(100,))
        hits += tc.shift_control(seg.pos[100], seg.r)["p_value"] <= 0.05
    # Nominal rate is 5%; 60 draws leave room for chance, not for a broken test.
    assert hits <= 9


def test_shift_control_charges_every_rotation_the_same_cost():
    rng = np.random.default_rng(7)
    pos = (rng.random(300) > 0.5).astype(float)
    zero = np.zeros(300)
    free = tc.shift_control(pos, zero, cost=0.0)
    paid = tc.shift_control(pos, zero, cost=0.01)
    assert free["observed_mean_daily"] == 0.0
    assert paid["observed_mean_daily"] < 0.0
    # With no returns every rotation ties with the observed series.
    assert paid["p_value"] == 1.0


def test_the_rule_earns_nothing_on_a_random_walk():
    means = []
    for seed in range(60):
        bars = bars_from_closes(random_walk(1500, seed=500 + seed))
        seg = tc.build_segment(bars, 200, 1499, grid=(100,))
        means.append(seg.net[100].mean())
    mean, se = np.mean(means), np.std(means, ddof=1) / np.sqrt(len(means))
    assert mean < 3 * se          # not distinguishable from zero on the upside


# --- verdicts --------------------------------------------------------------

def _crit(**flags):
    base = {"C1": True, "C2": True, "C3": True, "C4": True, "C5": True}
    base.update(flags)
    return base


def test_history_verdict_follows_the_specification():
    assert tc.history_verdict(_crit()) == tc.H3_PASS
    assert tc.history_verdict(_crit(C3=False)) == tc.H3_TIMING_ONLY
    for name in ("C1", "C2", "C4", "C5"):
        assert tc.history_verdict(_crit(**{name: False})) == tc.H3_FAIL
        assert tc.history_verdict(_crit(C3=False, **{name: False})) == tc.H3_FAIL


def test_the_seal_can_lower_a_verdict_and_never_raise_it():
    ok = {"S1": True, "S2": True}
    assert tc.final_verdict(tc.H3_PASS, ok) == tc.H3_PASS
    assert tc.final_verdict(tc.H3_PASS, {"S1": True, "S2": None}) == tc.H3_PASS
    assert tc.final_verdict(tc.H3_PASS, {"S1": True, "S2": False}) == tc.H3_TIMING_ONLY
    assert tc.final_verdict(tc.H3_PASS, {"S1": False, "S2": True}) == tc.H3_FAIL
    assert tc.final_verdict(tc.H3_TIMING_ONLY, ok) == tc.H3_TIMING_ONLY
    assert tc.final_verdict(tc.H3_TIMING_ONLY, {"S1": True, "S2": False}) == tc.H3_TIMING_ONLY
    assert tc.final_verdict(tc.H3_TIMING_ONLY, {"S1": False, "S2": None}) == tc.H3_FAIL
    assert tc.final_verdict(tc.H3_FAIL, ok) == tc.H3_FAIL


def _segment(r, pos):
    r, pos = np.asarray(r, dtype=float), np.asarray(pos, dtype=float)
    return tc.Segment(lo=1, hi=1 + r.size, r=r, pos={100: pos}, prev_pos={100: 0.0},
                      net={100: tc.net_returns(pos, r, 0.0)},
                      hold=tc.hold_returns(r, 0.0))


def test_on_a_rising_seal_the_rule_must_simply_make_money():
    up = _segment([0.01] * 10, [1] * 5 + [0] * 5)
    assert tc.holdout_criteria(up)["S1"] is True
    flat = _segment([0.01] * 10, [0] * 10)
    assert tc.holdout_criteria(flat)["S1"] is False


def test_on_a_falling_seal_the_rule_must_lose_less_than_holding():
    down = _segment([-0.01] * 10, [1] * 3 + [0] * 7)
    crit = tc.holdout_criteria(down)
    assert crit["hold_total_return"] < crit["total_return"] < 0 and crit["S1"] is True
    same = _segment([-0.01] * 10, [1] * 10)
    assert tc.holdout_criteria(same)["S1"] is False


def test_the_drawdown_test_on_the_seal_needs_a_real_fall_in_the_benchmark():
    shallow = _segment([-0.01] * 10, [0] * 10)          # hold falls ~9.6%
    crit = tc.holdout_criteria(shallow)
    assert crit["S2_evaluated"] is False and crit["S2"] is None
    deep = _segment([-0.05] * 10, [1] * 2 + [0] * 8)    # hold falls ~40%
    crit = tc.holdout_criteria(deep)
    assert crit["S2_evaluated"] is True and crit["S2"] is True
    held = _segment([-0.05] * 10, [1] * 8 + [0] * 2)
    assert tc.holdout_criteria(held)["S2"] is False


# --- the evaluator ---------------------------------------------------------

def _write_inputs(tmp_path, series: dict[str, np.ndarray], *, doc: bool = True):
    directory = tmp_path / "tv"
    directory.mkdir()
    files = {}
    for symbol, closes in series.items():
        bars = bars_from_closes(closes)
        name = ev.file_stem(symbol) + ".csv"
        with open(directory / name, "w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["t", "o", "h", "l", "c"])
            for row in zip(bars.t, bars.o, bars.h, bars.l, bars.c):
                writer.writerow([int(row[0]), *[repr(float(x)) for x in row[1:]]])
        sha = hashlib.sha256((directory / name).read_bytes()).hexdigest()
        files[symbol] = {"name": name, "sha256": sha, "rows": len(bars),
                         "first_day": ev._day(bars.t[0]), "last_day": ev._day(bars.t[-1])}
    (directory / ev.MANIFEST_NAME).write_text(json.dumps({"files": files}))
    data_doc = tmp_path / "DATA.md"
    if doc:
        data_doc.write_text("\n".join(e["sha256"] for e in files.values()))
    return str(directory), str(data_doc), files


def _run(tmp_path, series, **kw):
    directory, data_doc, _ = _write_inputs(tmp_path, series)
    return ev.run(directory, registry_path=str(tmp_path / "trials.jsonl"),
                  data_doc=data_doc, **kw)


def test_three_trials_are_declared_and_redeclaring_adds_none(tmp_path):
    path = str(tmp_path / "trials.jsonl")
    _, first = ev.declare_trials(path)
    size = os.path.getsize(path)
    _, second = ev.declare_trials(path)
    assert first == second and len(set(first.values())) == 3
    assert os.path.getsize(path) == size


def test_the_committed_registry_holds_the_trials_of_the_committed_specification():
    """Editing SPEC.md after the freeze changes every trial id, and this fails."""
    with open(ev.REGISTRY_PATH, encoding="utf-8") as fh:
        registry = fh.read()
    for n, identity in ev.trial_identities().items():
        assert identity.trial_id in registry, f"N={n} is not declared"


def test_a_file_that_differs_from_its_manifest_is_refused(tmp_path):
    directory, data_doc, files = _write_inputs(
        tmp_path, {ev.PRIMARY_SYMBOL: random_walk(3400, seed=8)})
    with open(os.path.join(directory, files[ev.PRIMARY_SYMBOL]["name"]), "a") as fh:
        fh.write("\n")
    with pytest.raises(ev.InputError, match="does not match the manifest"):
        ev.load_manifest(directory, data_doc)


def test_a_file_whose_hash_is_not_on_record_is_refused(tmp_path):
    directory, data_doc, _ = _write_inputs(
        tmp_path, {ev.PRIMARY_SYMBOL: random_walk(3400, seed=9)})
    with open(data_doc, "w") as fh:
        fh.write("nothing recorded")
    with pytest.raises(ev.InputError, match="not recorded"):
        ev.load_manifest(directory, data_doc)


def test_without_the_flag_the_sealed_stretch_is_not_computed(tmp_path):
    result = _run(tmp_path, {ev.PRIMARY_SYMBOL: regime_closes(3400, seed=10)})
    assert result["holdout"] is None and result["holdout_opened"] is False
    assert result["verdict"] == result["history"]["verdict"]
    assert result["history"]["last_day"] == "2025-05-31"
    report = ev.format_report(result)
    assert "Печать не открыта" in report and "## Печать:" not in report


def test_a_rule_that_failed_the_history_does_not_get_the_seal_opened(tmp_path):
    with pytest.raises(ev.InputError, match="H3_FAIL"):
        _run(tmp_path, {ev.PRIMARY_SYMBOL: random_walk(3400, seed=11)},
             open_holdout=True)


def test_a_trending_market_passes_the_timing_criteria_and_opens_the_seal(tmp_path):
    series = {ev.PRIMARY_SYMBOL: regime_closes(3400, seed=12),
              "BINANCE:ETHUSDT": regime_closes(3400, seed=13),
              "BINANCE:SOLUSDT": regime_closes(1900, seed=14)}
    result = _run(tmp_path, series, open_holdout=True)
    crit = result["history"]["criteria"]
    assert crit["C1"] and crit["C2"] and crit["C4"] and crit["C5"]
    assert result["history"]["verdict"] in (tc.H3_PASS, tc.H3_TIMING_ONLY)
    assert result["holdout_opened"] and result["holdout"]["first_day"] == "2025-06-01"
    assert set(result["replication"]) == {"BINANCE:ETHUSDT", "BINANCE:SOLUSDT"}
    assert "holdout" in result["replication"]["BINANCE:ETHUSDT"]
    report = ev.format_report(result)
    assert f"## Вердикт: `{result['verdict']}`" in report
    assert "## Печать: 2025-06-01" in report and "BINANCE:SOLUSDT" in report


def test_the_deflation_counts_the_trials_the_registry_holds(tmp_path):
    result = _run(tmp_path, {ev.PRIMARY_SYMBOL: regime_closes(3400, seed=16)})
    crit = result["history"]["criteria"]
    assert crit["dsr_trials"] == tc.N_TRIALS == 3
    provenance = crit["dsr_detail"]["provenance"]
    assert provenance["trial_id"] == result["trial_ids"][tc.PRIMARY_N]
    assert provenance["scope"]["target_family"] == tc.TARGET_FAMILY
    assert sorted(provenance["trial_ids"]) == sorted(result["trial_ids"].values())


def test_a_rule_that_never_traded_has_no_ratio_rather_than_a_zero():
    assert np.isnan(tc.risk_adjusted(np.zeros(100)))
    assert np.isnan(tc.risk_adjusted(np.array([0.01, -0.01])))


def test_every_run_is_recorded_against_its_declared_trial(tmp_path):
    result = _run(tmp_path, {ev.PRIMARY_SYMBOL: regime_closes(3400, seed=15)})
    with open(tmp_path / "trials.jsonl", encoding="utf-8") as fh:
        text = fh.read()
    for trial_id in result["trial_ids"].values():
        assert text.count(trial_id) >= 2          # declaration and execution
    assert result["dataset_version"] in text


def test_hand_written_notes_follow_the_numbers_and_do_not_replace_them(tmp_path):
    result = _run(tmp_path, {ev.PRIMARY_SYMBOL: regime_closes(3400, seed=17)})
    plain = ev.format_report(result)
    noted = ev.format_report(result, "## Как это читать\n\nтекст")
    assert noted.startswith(plain) and noted.endswith("текст\n")
    assert ev.format_report(result, "  \n") == plain
