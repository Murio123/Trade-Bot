"""Historical backtest that replicates the LIVE profile logic.

Walks the profile's entry timeframe (swing 1H / intraday 15m) and reconstructs
the market context as-of each bar exactly like the live engine: HTF bias from
the trend timeframe, Order Blocks / FVG from the higher zone timeframes,
premium/discount, liquidity sweep, reversal — then the same confluence score
and gates. Each qualified setup is resolved with the same lifecycle the live
journal uses (stop / TP1->breakeven / TP2), net of trading costs, and results
are aggregated over a score-threshold sweep with the profile cooldown.

Note: on-chain / liquidation-map history is unavailable, so the macro points
and the wait-for-sweep gate are not reproduced. Funding history IS fetched and
charged over each trade's actual holding interval (P1); when the fetch fails
the report says so instead of quietly holding positions for free. The MTF
confidence modifier only affects the reported confidence in live (never the
score or the outcome), so it is irrelevant here. Everything price-based —
including the structural stop/targets and the multi-TF trend-aligned
reversal bonus — mirrors the live cascade.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any

import config
from analyzer.binance import BinanceClient
from analyzer.cvd import compute_cvd_from_klines, cvd_series
from analyzer.divergence import detect_divergence
from analyzer.equilibrium import compute_equilibrium
from analyzer.indicators import compute_indicators
from analyzer.liquidity import detect_liquidity
from analyzer.reversal import detect_reversal
from analyzer.volume_profile import compute_volume_profile
from pipeline import (REVERSAL_TFS, _build_htf_zones, _near_key_level,
                      _stop_atr, _structural_stop, _structure_targets)
from risk.position_sizing import calculate_position
from signal_engine.confluence import (calculate_confluence_score,
                                      has_diverse_confirmation)
from analyzer.volatility import analyze_volatility
from signal_engine.htf_filter import apply_htf_policy, get_htf_bias
from signal_engine.profiles import get_profile
from signal_engine.regime import detect_regime, weighted_total
from signal_engine.no_trade_gate import effective_expected_move
from signal_engine.vetoes import TF_HOURS, abnormal_volatility, dead_zone
from validation.funding import (FundingDataUnavailable, FundingError,
                                FundingSeries, series_from_binance_records)
from validation.trade_costs import FUNDING_NOT_MODELLED, trade_costs

log = logging.getLogger(__name__)

THRESHOLDS = [5, 6, 7, 8, 9, 10]
# Below this many trades a threshold's mean R is not evidence of anything: the
# interval around it is wider than any edge this engine could plausibly have.
# It used to be 8, and the report then named a "best" threshold and projected
# its return per month — from a handful of trades, picked as the maximum of six
# tries on the same history it was reported on.
MIN_TRADES_FOR_VERDICT = 100
MAX_BARS = 1200          # entry bars to walk (bounds runtime)
ENTRY_HISTORY = 3000     # entry candles to page back for a stable sample


async def _fetch_history(binance, interval: str, target: int) -> "pd.DataFrame":
    """Page klines backwards to assemble `target` candles for a stable sample."""
    import pandas as pd
    frames, end = [], None
    for _ in range(12):  # safety cap on pages
        df = await binance.klines(interval, limit=1000, end_time=end)
        if df is None or len(df) == 0:
            break
        frames.append(df)
        if sum(len(f) for f in frames) >= target or len(df) < 1000:
            break
        end = int(df["open_time"].iloc[0].timestamp() * 1000) - 1
    if not frames:
        return await binance.klines(interval, limit=1000)
    full = (pd.concat(frames).drop_duplicates("open_time")
            .sort_values("open_time").reset_index(drop=True))
    return full.iloc[-target:].reset_index(drop=True)


def _close_ms(df: "pd.DataFrame"):
    """close_time in epoch ms — the holding-interval clock for funding.

    NaT is refused rather than coerced: pandas turns NaT into int64 min, which
    would place every settlement lookup in 1677 and silently zero the bill.
    """
    import pandas as pd

    if "close_time" not in df.columns:
        raise ValueError("close_time column is required for funding accounting")
    col = df["close_time"]
    if col.isna().any():
        raise ValueError("close_time contains NaT")
    return (pd.to_datetime(col, utc=True).astype("int64") // 1_000_000).to_numpy()


async def _fetch_funding(binance: BinanceClient, entry_df: "pd.DataFrame"):
    """Funding settlements covering the walked window, or a loud opt-out.

    Paged forward from one settlement interval BEFORE the first entry bar so the
    series brackets every holding interval the walk can produce; the coverage
    check in validation.funding is strict at the left edge.

    On any failure this returns FUNDING_NOT_MODELLED, which propagates into the
    report as an explicit "funding not charged" line. That is deliberately not
    the same thing as charging zero silently: the reader is told the number is
    optimistic and by which term.
    """
    try:
        close_ms = _close_ms(entry_df)
        start = int(close_ms[0]) - 12 * 3_600_000
        end = int(close_ms[-1]) + 12 * 3_600_000
        records: list[dict[str, Any]] = []
        cursor = start
        for _ in range(12):  # safety cap on pages, as in _fetch_history
            page = await binance.funding_history(start_time=cursor, end_time=end,
                                                 limit=1000)
            if not page:
                break
            records.extend(page)
            if len(page) < 1000:
                break
            cursor = int(page[-1]["fundingTime"]) + 1
        return series_from_binance_records(records, symbol=config.SYMBOL)
    except (FundingDataUnavailable, FundingError, ValueError, KeyError,
            IndexError) as exc:
        log.warning("backtest: funding history unavailable (%s); "
                    "net numbers will exclude funding", exc)
        return FUNDING_NOT_MODELLED
    except Exception:  # noqa: BLE001 - a bot command must not die on this
        log.exception("backtest: funding fetch failed")
        return FUNDING_NOT_MODELLED


def _htf_policy_ctx(rev: dict[str, Any], bull_tfs: int, bear_tfs: int,
                    eq: dict[str, Any], liq: dict[str, Any],
                    ob: dict[str, Any], fvg: dict[str, Any],
                    cvd: dict[str, Any], bullish_div: bool,
                    bearish_div: bool) -> dict[str, Any]:
    """Per-bar context in the nested shape the HTF policies read.

    ``block_counter_trend`` ignores ctx, so passing this changes no result for
    any shipped trend profile; it exists so the backtest calls the gate with
    the same arguments as the live cascade rather than through a call that
    structurally cannot admit a ``require_exhaustion`` setup.

    ``funding`` is deliberately ABSENT rather than fabricated: the walk carries
    no funding history, and a missing mandatory source makes the exhaustion
    predicates fail closed (see exhaustion.REQUIRED_CTX_KEYS). A bounce
    backtest therefore reports zero counter-trend entries — the honest answer.
    Faking an empty funding dict would instead pass the "funding is not crowded
    against us" condition vacuously and inflate the results.
    """
    return {
        "reversal": rev,
        "reversal_mtf": {"bull_tf_count": bull_tfs, "bear_tf_count": bear_tfs},
        "equilibrium": eq,
        "liquidity": liq,
        "order_blocks": ob,
        "fvg": fvg,
        "cvd": cvd,
        "divergence": {"bullish_divergence": bullish_div,
                       "bearish_divergence": bearish_div},
    }


async def run_backtest(binance: BinanceClient, profile_name: str = "swing",
                       warmup: int = 210) -> str:
    profile = get_profile(profile_name)
    entry_tf = profile["entry"]
    htf = profile["htf"]
    zone_tfs = profile["zone_tfs"]

    # Entry timeframe: page back for a large, stable sample. Higher timeframes
    # already cover long history in one request.
    other_tfs = [t for t in ({htf, "1d"} | set(zone_tfs)) if t != entry_tf]
    entry_df, *other_frames = await asyncio.gather(
        _fetch_history(binance, entry_tf, ENTRY_HISTORY),
        *[binance.klines(t, limit=500) for t in other_tfs],
    )
    dfs = {entry_tf: entry_df}
    dfs.update(dict(zip(other_tfs, other_frames)))

    # P1: funding over the real holding interval. Fetched here because the walk
    # runs off the event loop and cannot await. A failure degrades LOUDLY — the
    # report prints that funding was not charged — rather than reverting to the
    # free-hold accounting this prerequisite removes.
    funding = await _fetch_funding(binance, entry_df)

    # The bar-by-bar walk is CPU-heavy pandas work (~10s); run it off the event
    # loop so Telegram handlers and the scheduler stay responsive.
    return await asyncio.to_thread(_walk, dfs, profile, warmup, funding)


def _walk(dfs: dict[str, Any], profile: dict[str, Any], warmup: int,
          funding: FundingSeries | Any) -> str:
    entry_tf = profile["entry"]
    htf = profile["htf"]
    zone_tfs = profile["zone_tfs"]
    entry_df = dfs[entry_tf]
    n = len(entry_df)
    entry_close_ms = _close_ms(entry_df)

    setups: list[dict[str, Any]] = []
    start = max(warmup, n - MAX_BARS)

    for i in range(start, n - 1):
        # 300-bar lookback = live parity (klines limit=300 minus the
        # dropped forming candle) — indicator warmup and the ATR-percentile
        # gate must see the same window the live cascade sees.
        entry_sub = entry_df.iloc[max(0, i - 299):i + 1]
        ind = compute_indicators(entry_sub)
        atr = ind.get("atr")
        if not atr:
            continue
        t = entry_df["close_time"].iloc[i]
        price = float(entry_df["close"].iloc[i])

        # HTF bias, as-of this bar.
        htf_slice = dfs[htf][dfs[htf]["close_time"] <= t].iloc[-250:]
        if len(htf_slice) < 210:
            continue
        ind_htf = compute_indicators(htf_slice)
        htf_bias = get_htf_bias(ind_htf)

        # HTF zones (OB/FVG/levels) as-of this bar.
        zdfs, zinds = {}, {}
        for tf in zone_tfs:
            s = dfs[tf][dfs[tf]["close_time"] <= t].iloc[-160:]
            if len(s) >= 30:
                zdfs[tf] = s
                zinds[tf] = compute_indicators(s)
        if not zdfs:
            continue
        zones = _build_htf_zones(zdfs, zinds, list(zdfs.keys()), price, entry_sub)
        ob, fvg, levels = zones["order_blocks"], zones["fvg"], zones["levels"]

        # Stop ATR from the profile's stop timeframe, via the LIVE function.
        # It must be resolved from any computed frame, not only the HTF: swing
        # stops on 12H, intraday on 1H, bounce on 4H — none of which is their
        # htf. Reading only ind_htf silently fell back to the entry ATR and
        # made every such stop tighter than live. _stop_atr falls back to the
        # entry ATR when the timeframe is unavailable. Assigned here, after the
        # zone loop, because zinds is where those frames get computed.
        stop_atr = _stop_atr(profile,
                             {**zinds, entry_tf: ind, htf: ind_htf}, atr)

        eq = compute_equilibrium(htf_slice)
        liq = detect_liquidity(entry_sub, atr_value=atr)
        at_level = _near_key_level(price, levels, ob, fvg, max(atr * 0.3, price * 0.002))
        rev = detect_reversal(entry_sub, ind, cvd_series(entry_sub), at_key_level=at_level)

        # Multi-TF reversal (live parity for the trend_aligned_* bonus),
        # reusing slices/indicators already computed for this bar. Depending
        # on the profile only a subset of 1H/4H/12H/1D is available — the >=2
        # confirmation bar matches live on swing/position, approximates on
        # intraday (which live reads from the always-fetched 1h/4h/12h/1d).
        rev_frames: dict[str, Any] = {}
        if entry_tf in REVERSAL_TFS:
            rev_frames[entry_tf] = (entry_sub, ind)
        if htf in REVERSAL_TFS:
            rev_frames.setdefault(htf, (htf_slice, ind_htf))
        for tf in zdfs:
            if tf in REVERSAL_TFS:
                rev_frames.setdefault(tf, (zdfs[tf], zinds[tf]))
        bull_tfs = bear_tfs = 0
        for tf, (df_tf, ind_tf) in rev_frames.items():
            if tf == entry_tf:
                r_tf = rev
            else:
                r_tf = detect_reversal(df_tf, ind_tf, cvd_series(df_tf),
                                       at_key_level=at_level)
            bull_tfs += bool(r_tf.get("bullish_reversal"))
            bear_tfs += bool(r_tf.get("bearish_reversal"))
        ser = ind.get("_series", {})
        drsi = detect_divergence(entry_sub, ser.get("rsi"))
        dmacd = detect_divergence(entry_sub, ser.get("macd"))
        cvd = compute_cvd_from_klines(entry_sub)

        flat = dict(ind)
        flat.update({
            "bullish_divergence": drsi["bullish_divergence"] or dmacd["bullish_divergence"],
            "bearish_divergence": drsi["bearish_divergence"] or dmacd["bearish_divergence"],
            "price_in_bullish_ob": ob["price_in_bullish_ob"],
            "price_in_bearish_ob": ob["price_in_bearish_ob"],
            "rejection_wick": ob["rejection_wick"],
            "liquidity_swept_below": liq["liquidity_swept_below"],
            "liquidity_swept_above": liq["liquidity_swept_above"],
            "reversal_candle": liq["reversal_candle"],
            "price_in_bullish_fvg": fvg["price_in_bullish_fvg"],
            "price_in_bearish_fvg": fvg["price_in_bearish_fvg"],
            "in_discount": eq["zone"] == "discount",
            "in_premium": eq["zone"] == "premium",
            "bullish_reversal": rev["bullish_reversal"],
            "bearish_reversal": rev["bearish_reversal"],
            "reversal_strong_bull": rev["bull_strong"],
            "reversal_strong_bear": rev["bear_strong"],
            "cvd_bullish": cvd["cvd_bullish"],
            "cvd_bearish": cvd["cvd_bearish"],
            "funding": None, "exchange_netflow": None,
            # Prime setup (live parity): multi-TF bottom/top WITH the HTF trend.
            "trend_aligned_bottom": htf_bias == "bullish" and bull_tfs >= 2,
            "trend_aligned_top": htf_bias == "bearish" and bear_tfs >= 2,
        })

        _, ls, _ = calculate_confluence_score(flat, "long")
        _, ss, _ = calculate_confluence_score(flat, "short")
        # Regime-weighted totals, live parity (regime from the 1D frame; the
        # 1D volatility overlay is skipped — no per-bar 1D ATR history here).
        regime = detect_regime(ind_htf if htf == "1d" else None)
        lt = weighted_total(ls, regime)
        st = weighted_total(ss, regime)
        if lt == st:  # conflicted market — live blocks it too (direction_conflict)
            continue
        direction, total, scores = ("long", lt, ls) if lt > st else ("short", st, ss)

        policy_ctx = _htf_policy_ctx(rev, bull_tfs, bear_tfs, eq, liq, ob, fvg,
                                     cvd, flat["bullish_divergence"],
                                     flat["bearish_divergence"])
        if apply_htf_policy(direction, htf_bias, profile, policy_ctx) is None:
            continue
        if not has_diverse_confirmation(scores, config.MIN_DIVERSE_CATEGORIES):
            continue
        if total < min(THRESHOLDS):
            continue
        # Dead-zone veto, same as live (crowded-funding needs history we lack).
        if dead_zone(scores.get("structure", 0), eq):
            continue
        # Abnormal-volatility gate, same as live (freshness does not apply to
        # historical bars).
        if abnormal_volatility(analyze_volatility(
                entry_sub, tf_per_day=24.0 / TF_HOURS.get(entry_tf, 1.0))):
            continue

        pos = calculate_position(price, stop_atr, direction=direction,
                                 atr_multiplier=profile["atr_mult"],
                                 targets_r=profile["targets"])

        # Structural stop + structural targets, exactly as the live cascade
        # (pipeline.run_cascade) applies them after the ATR baseline.
        ctx_min = {"htf_levels": levels, "order_blocks": ob,
                   "volume_profile": compute_volume_profile(
                       zdfs.get(zone_tfs[0], entry_sub))}
        s_stop = _structural_stop(ctx_min, direction, price, stop_atr, profile)
        if s_stop is not None:
            sign = 1 if direction == "long" else -1
            dist = abs(price - s_stop)
            pos.update({
                "stop_loss": round(s_stop, 2),
                "target_1": round(price + sign * dist * profile["targets"][0], 2),
                "target_2": round(price + sign * dist * profile["targets"][1], 2),
            })
        risk = abs(price - pos["stop_loss"])
        tp1, tp2, _, _tp2_src = _structure_targets(ctx_min, direction, price, risk,
                                                   pos["target_1"], pos["target_2"])
        pos["target_1"], pos["target_2"] = tp1, tp2

        # Mode expected-move gate, live parity (quality filter, not a target).
        move = effective_expected_move(
            price, pos["target_2"], atr,
            profile.get("forecast_horizon_hours", 24.0),
            TF_HOURS.get(entry_tf, 1.0))
        if move < profile.get("minimum_expected_move_points", 0):
            continue

        outcome = _resolve(entry_df, i, direction, pos)
        if outcome is None:
            continue
        # Net result: fees + slippage + realized funding, all in R, through the
        # one canonical accounting layer (P1).
        risk_dist = abs(price - pos["stop_loss"])
        costs = trade_costs(entry_price=price, risk_distance=risk_dist,
                            side=direction,
                            entry_time=int(entry_close_ms[i]),
                            exit_time=int(entry_close_ms[outcome["exit_idx"]]),
                            funding=funding, gross_r=outcome["r"])
        outcome["r"] = round(costs.net_r, 2)
        setups.append({"idx": i, "score": total, "direction": direction,
                       "funding_r": costs.funding_r,
                       "funding_settlements": costs.funding_settlements,
                       **outcome})

    cooldown_bars = max(1, int(round(profile["cooldown_hours"] / TF_HOURS.get(entry_tf, 1))))
    return _report(setups, profile, cooldown_bars, n - start,
                   funding_modelled=not isinstance(funding, type(
                       FUNDING_NOT_MODELLED)))


def _resolve(df, entry_idx: int, direction: str, pos: dict[str, Any]) -> dict[str, Any] | None:
    """Replay the LIVE trade lifecycle (same as bot/journal.evaluate_trade):

        stop hit            -> loss  (-1R)
        TP1 hit             -> stop moves to breakeven
        then back to entry  -> breakeven (0R)
        then TP2 hit        -> win (full R to TP2)

    Conservative: within a candle the stop is assumed to hit first.
    """
    entry, stop = pos["entry_price"], pos["stop_loss"]
    tp1, tp2 = pos["target_1"], pos["target_2"]
    risk = abs(entry - stop)
    long = direction == "long"
    hit_tp1 = False

    for j in range(entry_idx + 1, len(df)):
        high, low = float(df["high"].iloc[j]), float(df["low"].iloc[j])
        if not hit_tp1:
            stop_hit = (low <= stop) if long else (high >= stop)
            tp1_hit = (high >= tp1) if long else (low <= tp1)
            if stop_hit:
                return {"outcome": "loss", "r": -1.0, "exit_idx": j}
            if tp1_hit:
                hit_tp1 = True
                # Same rule as bot/journal.evaluate_trade: the breakeven stop
                # takes effect from the NEXT candle (intra-candle order is
                # unknown; the TP1 candle must not close the trade at 0R).
                continue
        if hit_tp1:
            be_hit = (low <= entry) if long else (high >= entry)
            tp2_hit = (high >= tp2) if long else (low <= tp2)
            if be_hit:
                return {"outcome": "breakeven", "r": 0.0, "exit_idx": j}
            if tp2_hit:
                r = round(abs(tp2 - entry) / risk, 2) if risk else 0.0
                return {"outcome": "win", "r": r, "exit_idx": j}
    return None


def _aggregate(setups: list[dict[str, Any]], threshold: int, cooldown_bars: int) -> dict[str, Any]:
    """Trades a threshold would have taken, and what they made.

    One position per profile, as live: while a trade is unresolved the bot
    sends no second alert for that profile (journal.has_active_trade), so a
    setup that appears before the previous trade's exit bar is not a trade.
    Counting those inflated both the trade count and the total R, and made the
    "independent" trades of a streak share one price move.

    `ci_low`/`ci_high` bound the mean net R at ~95% (normal approximation);
    None below two trades.
    """
    taken, last_idx, busy_until = [], -10 ** 9, -1
    for s in setups:
        if s["score"] < threshold or s["idx"] - last_idx < cooldown_bars:
            continue
        if s["idx"] < busy_until:
            continue
        taken.append(s)
        last_idx = s["idx"]
        busy_until = s.get("exit_idx", s["idx"])
    total = len(taken)
    if total == 0:
        return {"threshold": threshold, "trades": 0}
    wins = sum(1 for t in taken if t["outcome"] == "win")
    total_r = sum(t["r"] for t in taken)
    avg_r = total_r / total
    ci_low = ci_high = None
    if total >= 2:
        var = sum((t["r"] - avg_r) ** 2 for t in taken) / (total - 1)
        half = 1.96 * (var / total) ** 0.5
        ci_low, ci_high = avg_r - half, avg_r + half
    return {"threshold": threshold, "trades": total, "winrate": wins / total * 100,
            "total_r": total_r, "avg_r": avg_r,
            "ci_low": ci_low, "ci_high": ci_high}


def _funding_line(setups: list[dict[str, Any]], funding_modelled: bool) -> str:
    """One honest clause about the funding term in the NET numbers above.

    When funding could not be fetched the reader is told outright, because a
    net number that skipped funding is optimistic and the size of the omission
    is not something the reader can infer.
    """
    if not funding_modelled:
        return " | funding НЕ начислен (нет истории) — NET завышен"
    paid = [s["funding_r"] for s in setups if s.get("funding_r") is not None]
    if not paid:
        return " + funding"
    avg = sum(paid) / len(paid)
    return f" + funding (в среднем {avg:+.3f}R/сделку)"


def _report(setups: list[dict[str, Any]], profile: dict[str, Any],
            cooldown_bars: int, bars: int, *,
            funding_modelled: bool = True) -> str:
    label = profile["label"]
    entry = profile["entry"].upper()
    if not setups:
        return (f"📊 Бэктест {label} ({entry} вход): подходящих сетапов не найдено "
                f"на доступной истории (~{bars} свечей).")

    rows = [_aggregate(setups, t, cooldown_bars) for t in THRESHOLDS]
    lines = [
        f"📊 Бэктест {label} | вход {entry}, зоны {'/'.join(t.upper() for t in profile['zone_tfs'])}",
        f"История: ~{bars} свечей {entry} | NET: комиссии 2×{config.TAKER_FEE_PCT:g}% "
        f"+ проскальзывание {config.SLIPPAGE_PCT:g}%" + _funding_line(
            setups, funding_modelled),
        "",
        "Порог │ Сделок │ Винрейт │   Σ R  │ Ср.R  │ 95% интервал ср.R",
        "──────┼────────┼─────────┼────────┼───────┼──────────────────",
    ]
    for r in rows:
        if r["trades"] == 0:
            lines.append(f"  {r['threshold']:>2}  │   0    │    —    │   —    │   —   │ —")
            continue
        interval = ("—" if r["ci_low"] is None
                    else f"{r['ci_low']:+.2f} … {r['ci_high']:+.2f}")
        lines.append(
            f"  {r['threshold']:>2}  │  {r['trades']:>3}   │  {r['winrate']:>4.0f}%  │ "
            f"{r['total_r']:>+5.1f} │ {r['avg_r']:>+.2f} │ {interval}")

    # A threshold is called out only when the sample can carry it: enough
    # trades AND an interval that stays above zero. Even then it is the best
    # of six looks at one history, which the note below says. No such
    # threshold — no "best" line and no monthly projection: a projection of a
    # number indistinguishable from zero is not information.
    proven = [r for r in rows if r.get("trades", 0) >= MIN_TRADES_FOR_VERDICT
              and (r.get("ci_low") or 0) > 0]
    largest = max((r.get("trades", 0) for r in rows), default=0)
    lines.append("")
    if proven:
        best = max(proven, key=lambda r: r["ci_low"])
        lines.append(f"Порог {best['threshold']}: ср. {best['avg_r']:+.2f}R при "
                     f"{best['trades']} сделках, интервал выше нуля "
                     f"({best['ci_low']:+.2f} … {best['ci_high']:+.2f}R).")
        lines += _monthly_projection(best, profile, bars)
    elif largest < MIN_TRADES_FOR_VERDICT:
        lines.append(f"Вывод сделать нельзя: максимум {largest} сделок на порог, "
                     f"нужно не меньше {MIN_TRADES_FOR_VERDICT}. Средний R при "
                     "таком числе сделок от нуля неотличим.")
    else:
        lines.append("Преимущество не показано: ни у одного порога интервал "
                     "среднего R не лежит выше нуля.")
    lines.append("")
    lines.append("ℹ️ Одиночный прогон; шесть порогов проверены на одной истории, "
                 "поэтому даже лучший из них завышен. Одна позиция на профиль, "
                 "как вживую. Оценка по живым данным здесь недоступна: нет "
                 "истории funding-перекоса, on-chain и макро. Измерение, а не "
                 "рекомендация; порог по нему выбирать нельзя.")
    if profile.get("htf") != "1d":
        # Parity drift D13, registered and deliberately not fixed here: the
        # offline research walk under tools/ is defined as a copy of this
        # one, and changing the regime changes the category weights under
        # every registered trial. Until that is done as its own stage the
        # report says so instead of leaving the reader to assume parity.
        lines.append("ℹ️ Для этого профиля режим рынка в бэктесте всегда "
                     "«диапазон»: он берётся только с дневного старшего ТФ, а "
                     "у профиля старший ТФ не дневной. Вживую режим считается "
                     "по 1D, поэтому веса категорий и score здесь и в проде "
                     "расходятся.")
    return "\n".join(lines)


def _monthly_projection(row: dict[str, Any], profile: dict[str, Any], bars: int) -> list[str]:
    from config import RISK_PERCENT
    tf_hours = TF_HOURS.get(profile["entry"], 1)
    period_days = max(bars * tf_hours / 24, 1)
    per_month = 30 / period_days
    trades_pm = row["trades"] * per_month
    r_pm = row["total_r"] * per_month
    ret_pm = r_pm * RISK_PERCENT   # each 1R == RISK_PERCENT of the account
    out = [
        "",
        f"📅 Проекция (риск {RISK_PERCENT:g}%/сделку, история ~{period_days:.0f} дн):",
        f"  ~{trades_pm:.0f} сделок/мес | ~{r_pm:+.1f}R/мес | ≈ {ret_pm:+.1f}%/мес",
    ]
    return out
