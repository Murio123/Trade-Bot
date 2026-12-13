"""H4: volatility-sized positions, checked on series whose answer is known.

Synthetic prices only; written before the first run on real prices.
"""
from __future__ import annotations

import numpy as np
import pytest

from tests.test_trend_core import (_write_inputs, bars_from_closes,
                                   random_walk, regime_closes)
from tools import h3_evaluate as h3
from tools import h4_evaluate as h4
from tools import trend_core as tc


def test_constants_are_the_ones_the_specification_states():
    with open(h4.SPEC_PATH, encoding="utf-8") as fh:
        spec = fh.read()
    assert "{30%, 40%, 50%}" in spec and h4.TARGET_GRID == (0.30, 0.40, 0.50)
    assert "**основная — 40%**" in spec and h4.PRIMARY_TARGET == 0.40
    assert "полупериод EWMA 30 дней" in spec and h4.HALFLIFE_DAYS == 30
    assert "полоса пересмотра 10 п.п." in spec and h4.BAND == 0.10
    assert "0.5 × просадки «держать»" in spec and h4.DRAWDOWN_RATIO == 0.5
    assert h4.REGISTRY_PATH == h3.REGISTRY_PATH


def test_a_steady_daily_move_gives_the_volatility_it_implies():
    closes = 100.0 * np.exp(0.02 * np.arange(200))
    sigma = h4.ewma_sigma(closes)
    assert np.isnan(sigma[0])
    assert sigma[1:] == pytest.approx(0.02 * np.sqrt(365))


def test_the_forecast_reacts_to_a_shock_and_then_forgets_half_in_a_halflife():
    g = np.zeros(200)
    g[100] = 0.10
    sigma = h4.ewma_sigma(100.0 * np.exp(np.cumsum(g)))
    # The move of day 100 is in that day's close, so in that day's forecast.
    assert sigma[99] == 0.0 and sigma[100] > 0.0
    assert (sigma[130] / sigma[100]) ** 2 == pytest.approx(0.5, rel=1e-9)


def test_the_forecast_never_reads_a_later_close():
    closes = random_walk(300, seed=21)
    changed = closes.copy()
    changed[200:] *= 2.0
    assert np.array_equal(h4.ewma_sigma(closes)[:200], h4.ewma_sigma(changed)[:200],
                          equal_nan=True)


def test_the_share_is_capped_at_one_and_applies_from_the_next_day():
    state = np.array([1.0, 1.0, 1.0, 0.0, 1.0])
    sigma = np.array([np.nan, 0.80, 0.20, 0.40, 0.0])
    w = h4.target_weights(state, sigma, 0.40)
    #       day0  from nan  0.4/0.8  capped  state 0
    assert w.tolist() == pytest.approx([0.0, 0.0, 0.5, 1.0, 0.0])
    # A price that did not move has no measured risk; the cap, not infinity.
    assert h4.target_weights(np.ones(3), np.array([0.0, 0.0, 0.0]), 0.4)[1:].tolist() == [1.0, 1.0]


def test_the_held_share_moves_only_on_entry_exit_or_past_the_band():
    target = np.array([0.0, 0.50, 0.55, 0.59, 0.61, 0.58, 0.0, 0.30, 0.38, 0.41])
    held = h4.banded(target, band=0.10)
    assert held.tolist() == pytest.approx(
        [0.0, 0.50, 0.50, 0.50, 0.61, 0.61, 0.0, 0.30, 0.30, 0.41])


def test_the_benchmark_carries_the_same_average_exposure():
    bars = bars_from_closes(regime_closes(1500, seed=22))
    cmp = h4.compare(bars, 200, 1499, 0.40)
    assert cmp["benchmark"]["mean_weight"] == pytest.approx(cmp["h4"]["mean_weight"])
    assert 0.0 < cmp["fraction"] <= 1.0
    # The benchmark is H3 scaled: its drawdown can only be smaller than H3's.
    assert cmp["benchmark"]["max_drawdown"] <= cmp["h3_full"]["max_drawdown"] + 1e-12


def test_a_target_too_high_to_bind_reproduces_h3_exactly():
    bars = bars_from_closes(regime_closes(1500, seed=23))
    cmp = h4.compare(bars, 200, 1499, 100.0)
    assert cmp["fraction"] == pytest.approx(1.0)
    assert cmp["h4"]["total_return"] == pytest.approx(cmp["h3_full"]["total_return"])
    assert cmp["h4"]["max_drawdown"] == pytest.approx(cmp["h3_full"]["max_drawdown"])


def _cmp(dd, bench_dd, total, bench_total, hold_dd=0.8):
    return {"h4": {"max_drawdown": dd, "total_return": total},
            "benchmark": {"max_drawdown": bench_dd, "total_return": bench_total},
            "hold": {"max_drawdown": hold_dd}}


def test_verdict_needs_all_four_criteria():
    good = {0.30: _cmp(0.2, 0.3, 1.0, 0.9), 0.40: _cmp(0.3, 0.35, 2.0, 1.5),
            0.50: _cmp(0.35, 0.4, 2.5, 2.0)}
    crit = h4.criteria(good)
    assert crit == {"D1": True, "D2": True, "D3": True, "D4": True}
    assert h4.verdict(crit) == h4.H4_CANDIDATE
    for change in ({0.40: _cmp(0.45, 0.5, 2.0, 1.5)},        # D1: above half of hold
                   {0.40: _cmp(0.36, 0.35, 2.0, 1.5)},       # D2: worse than benchmark
                   {0.40: _cmp(0.3, 0.35, 1.4, 1.5)},        # D3: gave up return
                   {0.50: _cmp(0.41, 0.4, 2.5, 2.0)}):       # D4: no plateau
        assert h4.verdict(h4.criteria({**good, **change})) == h4.H4_NO_VALUE


def test_an_equal_drawdown_is_not_a_smaller_one():
    same = {t: _cmp(0.3, 0.3, 2.0, 1.5) for t in h4.TARGET_GRID}
    assert h4.criteria(same)["D2"] is False


def test_a_run_declares_three_more_trials_in_the_same_family(tmp_path):
    directory, data_doc, _ = _write_inputs(
        tmp_path, {h3.PRIMARY_SYMBOL: regime_closes(3400, seed=24),
                   "BINANCE:ETHUSDT": regime_closes(3400, seed=25)})
    registry = str(tmp_path / "trials.jsonl")
    h3.declare_trials(registry)
    result = h4.run(directory, registry_path=registry, data_doc=data_doc)
    assert result["verdict"] in (h4.H4_CANDIDATE, h4.H4_NO_VALUE)
    assert len(set(result["trial_ids"].values())) == 3
    assert len(result["subperiods"]) == 2
    assert result["subperiods"][0]["last_day"] == "2025-05-31"
    assert result["subperiods"][1]["first_day"] == "2025-06-01"
    report = h4.format_report(result)
    assert f"## Вердикт: `{result['verdict']}`" in report
    assert "описание, а не доказательство" in report and "BINANCE:ETHUSDT" in report
    # H3 measured after H4 is deflated against all six.
    again = h3.run(directory, registry_path=registry, data_doc=data_doc)
    assert again["history"]["criteria"]["dsr_trials"] == 6


def test_the_committed_registry_holds_the_trials_of_the_committed_specification():
    with open(h4.REGISTRY_PATH, encoding="utf-8") as fh:
        registry = fh.read()
    for target, identity in h4.trial_identities().items():
        assert identity.trial_id in registry, f"σ*={target} is not declared"
