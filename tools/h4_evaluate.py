"""H4: does a volatility forecast size the H3 position better than a constant
fraction of the same average exposure?

    python -m tools.h4_evaluate --dir data/import/tv --out reports/h4/RESULT.md

Executes `reports/h4/SPEC.md` and nothing else. There is no sealed stretch
left for this family (H3 opened it), so the result is a description and the
best verdict is `H4_CANDIDATE`. Offline and read-only; same input files as H3.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from typing import Any

import numpy as np

from tools import h3_evaluate as h3
from tools import trend_core as tc
from validation.trial_registry import (Evidence, TIER_COMMITTED_DOCUMENT,
                                       TrialIdentity, TrialRecord,
                                       TrialRegistry)

SPEC_PATH = os.path.join("reports", "h4", "SPEC.md")
NOTES_PATH = os.path.join("reports", "h4", "NOTES.md")
REGISTRY_PATH = h3.REGISTRY_PATH            # one family, one count (SPEC §9)
SPEC_FROZEN_AT = "2026-12-13T00:00:00+00:00"

# --- frozen by SPEC.md -------------------------------------------------------
TARGET_GRID = (0.30, 0.40, 0.50)
PRIMARY_TARGET = 0.40
HALFLIFE_DAYS = 30
BAND = 0.10
DRAWDOWN_RATIO = 0.5
SUBPERIODS = (("2018-03-05", tc.HOLDOUT_START), (tc.HOLDOUT_START, None))

H4_CANDIDATE = "H4_CANDIDATE"
H4_NO_VALUE = "H4_NO_VALUE"


# --- the rule ----------------------------------------------------------------

def ewma_sigma(close: np.ndarray, halflife: int = HALFLIFE_DAYS) -> np.ndarray:
    """§5.1–5.2: annualised EWMA volatility of daily log returns.

    `sigma[t]` uses closes up to and including day t. Day 0 has no return and
    therefore no forecast (NaN).
    """
    c = np.asarray(close, dtype=float)
    sigma = np.full(c.size, np.nan)
    if c.size < 2:
        return sigma
    g2 = np.log(c[1:] / c[:-1]) ** 2
    lam = 0.5 ** (1.0 / halflife)
    v = g2[0]
    sigma[1] = np.sqrt(tc.ANNUAL_DAYS * v)
    for i in range(1, g2.size):
        v = lam * v + (1.0 - lam) * g2[i]
        sigma[i + 1] = np.sqrt(tc.ANNUAL_DAYS * v)
    return sigma


def target_weights(state: np.ndarray, sigma: np.ndarray, target: float) -> np.ndarray:
    """§5.3: tomorrow's share is today's state times min(1, σ*/σ). No leverage.

    A forecast of zero (a price that did not move) caps at 1; a missing
    forecast means no position.
    """
    s = np.asarray(state, dtype=float)
    sg = np.asarray(sigma, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.where(sg > 0, np.minimum(1.0, target / sg), 1.0)
    scale = np.where(np.isnan(sg), 0.0, scale)
    out = np.zeros(s.size)
    out[1:] = (s * scale)[:-1]
    return out


def banded(target: np.ndarray, band: float = BAND) -> np.ndarray:
    """§5.4: the held share moves only on entry, on exit, or past the band."""
    held = np.zeros(np.asarray(target).size)
    w = 0.0
    for i, t in enumerate(np.asarray(target, dtype=float)):
        if t == 0.0 or w == 0.0 or abs(t - w) >= band:
            w = float(t)
        held[i] = w
    return held


def weights(bars: tc.Bars, target: float, hi: int | None = None) -> np.ndarray:
    hi = len(bars) if hi is None else hi
    close = bars.c[:hi]
    return banded(target_weights(tc.sma_state(close, tc.PRIMARY_N),
                                 ewma_sigma(close), target))


# --- evaluation ------------------------------------------------------------

def _describe(net: np.ndarray, w: np.ndarray, prev: float) -> dict[str, Any]:
    out = tc.describe(net, w, prev)
    out["mean_weight"] = out.pop("time_in_market")
    out["turnover"] = float(np.sum(np.abs(np.diff(w, prepend=prev))))
    out.pop("round_trips")
    return out


def compare(bars: tc.Bars, lo: int, hi: int, target: float) -> dict[str, Any]:
    """H4 at `target` against H3 at the constant fraction of equal exposure."""
    seg = tc.build_segment(bars, lo, hi, grid=(tc.PRIMARY_N,))
    pos, base_net = seg.pos[tc.PRIMARY_N], seg.net[tc.PRIMARY_N]
    full = weights(bars, target, hi)
    w, prev = full[lo:hi], float(full[lo - 1])
    net = tc.net_returns(w, seg.r, tc.COST_PER_SIDE, prev)
    mean_pos = float(pos.mean())
    fraction = float(w.mean()) / mean_pos if mean_pos > 0 else 0.0
    bench_net = fraction * base_net                       # §5.6, exactly
    return {
        "target": target, "fraction": fraction,
        "h4": _describe(net, w, prev),
        "benchmark": _describe(bench_net, fraction * pos,
                               fraction * seg.prev_pos[tc.PRIMARY_N]),
        "h3_full": _describe(base_net, pos, seg.prev_pos[tc.PRIMARY_N]),
        "hold": _describe(seg.hold, np.ones(seg.r.size), 0.0),
        "first_day": h3._day(bars.t[lo]), "last_day": h3._day(bars.t[hi - 1]),
    }


def criteria(by_target: dict[float, dict[str, Any]]) -> dict[str, Any]:
    """§6: D1–D4."""
    main = by_target[PRIMARY_TARGET]
    others = [by_target[t] for t in TARGET_GRID if t != PRIMARY_TARGET]
    return {
        "D1": bool(main["h4"]["max_drawdown"]
                   <= DRAWDOWN_RATIO * main["hold"]["max_drawdown"]),
        "D2": bool(main["h4"]["max_drawdown"] < main["benchmark"]["max_drawdown"]),
        "D3": bool(main["h4"]["total_return"] >= main["benchmark"]["total_return"]),
        "D4": bool(all(o["h4"]["max_drawdown"] < o["benchmark"]["max_drawdown"]
                       for o in others)),
    }


def verdict(crit: dict[str, Any]) -> str:
    return H4_CANDIDATE if all(crit[k] for k in ("D1", "D2", "D3", "D4")) else H4_NO_VALUE


def full_bounds(bars: tc.Bars) -> tuple[int, int]:
    """§5.7: from the 201st bar to the last day with a known next open."""
    if len(bars) - 1 - tc.WARMUP_BARS < 2:
        raise tc.SeriesError("the series is too short to evaluate")
    return tc.WARMUP_BARS, len(bars) - 1


def evaluate(bars: tc.Bars) -> dict[str, Any]:
    lo, hi = full_bounds(bars)
    by_target = {t: compare(bars, lo, hi, t) for t in TARGET_GRID}
    crit = criteria(by_target)
    split = min(max(tc.day_index(bars, tc.HOLDOUT_START), lo + 1), hi - 1)
    return {"by_target": {f"{t:.2f}": v for t, v in by_target.items()},
            "criteria": crit, "verdict": verdict(crit),
            "subperiods": [compare(bars, lo, split, PRIMARY_TARGET),
                           compare(bars, split, hi, PRIMARY_TARGET)]}


# --- registry --------------------------------------------------------------

def trial_identities(spec_path: str = SPEC_PATH) -> dict[float, TrialIdentity]:
    spec_sha = h3.sha256_file(spec_path)
    return {t: TrialIdentity.build(
        research_objective="daily_trend_core", research_stage="H4",
        hypothesis="an EWMA volatility forecast sizes the trend position "
                   "better than a constant fraction of equal exposure",
        symbol="BTCUSDT", dataset_contract="tradingview_ohlcv_1d_v1",
        parameters={"target_vol": t, "primary": t == PRIMARY_TARGET,
                    "halflife_days": HALFLIFE_DAYS, "band": BAND,
                    "sma_days": tc.PRIMARY_N},
        spec={"spec_sha256": spec_sha},
        criterion={"drawdown_ratio": DRAWDOWN_RATIO,
                   "cost_per_side": tc.COST_PER_SIDE}) for t in TARGET_GRID}


def declare_trials(registry_path: str = REGISTRY_PATH,
                   spec_path: str = SPEC_PATH) -> tuple[TrialRegistry, dict[float, str]]:
    spec_sha = h3.sha256_file(spec_path)
    os.makedirs(os.path.dirname(registry_path) or ".", exist_ok=True)
    registry = TrialRegistry(registry_path)
    ids: dict[float, str] = {}
    for t, identity in trial_identities(spec_path).items():
        registry.declare(TrialRecord(
            identity=identity, created_at=SPEC_FROZEN_AT,
            target_family=tc.TARGET_FAMILY,
            evidence=(Evidence(TIER_COMMITTED_DOCUMENT, spec_path,
                               f"sha256 {spec_sha}"),),
            notes=f"H4 grid point target volatility {t:.0%}; no sealed data "
                  "remains for this family, so the run is descriptive."))
        ids[t] = identity.trial_id
    return registry, ids


def run(directory: str, *, registry_path: str = REGISTRY_PATH,
        spec_path: str = SPEC_PATH,
        data_doc: str | None = h3.DATA_DOC_PATH) -> dict[str, Any]:
    files = h3.load_manifest(directory, data_doc)
    if h3.PRIMARY_SYMBOL not in files:
        raise h3.InputError(f"{h3.PRIMARY_SYMBOL} is not in the manifest")
    dataset_version = hashlib.sha256(json.dumps(
        {s: e["sha256"] for s, e in sorted(files.items())},
        sort_keys=True).encode()).hexdigest()
    registry, trial_ids = declare_trials(registry_path, spec_path)
    started = datetime.now(timezone.utc).isoformat()

    def bars_of(symbol: str) -> tc.Bars:
        return h3.load_bars(os.path.join(directory, files[symbol]["name"]))

    result = evaluate(bars_of(h3.PRIMARY_SYMBOL))
    result.update({
        "code_commit": h3._commit(), "dataset_version": dataset_version,
        "spec_sha256": h3.sha256_file(spec_path),
        "trial_ids": {f"{t:.2f}": i for t, i in trial_ids.items()},
        "replication": {}})
    for symbol in h3.REPLICATION_SYMBOLS:
        if symbol in files:
            bars = bars_of(symbol)
            lo, hi = full_bounds(bars)
            result["replication"][symbol] = compare(bars, lo, hi, PRIMARY_TARGET)

    for t, trial_id in trial_ids.items():
        row = result["by_target"][f"{t:.2f}"]
        summary = {"max_drawdown": row["h4"]["max_drawdown"],
                   "benchmark_max_drawdown": row["benchmark"]["max_drawdown"],
                   "total_return": row["h4"]["total_return"],
                   "benchmark_total_return": row["benchmark"]["total_return"]}
        if t == PRIMARY_TARGET:
            summary["verdict"] = result["verdict"]
        registry.record_execution(
            trial_id, code_commit=result["code_commit"],
            dataset_version=dataset_version, started_at=started,
            outcome_summary=summary)
    return result


# --- report ----------------------------------------------------------------

_HEAD = ("| | Итог | CAGR | Макс. просадка | Средняя доля | Оборот |\n"
         "|---|---|---|---|---|---|")


def _row(label: str, d: dict[str, Any]) -> str:
    return (f"| {label} | {h3._pct(d['total_return'])} | {h3._pct(d['cagr'])} | "
            f"{d['max_drawdown'] * 100:.1f}% | {d['mean_weight'] * 100:.0f}% | "
            f"{d['turnover']:.1f} |")


def _block(cmp: dict[str, Any]) -> list[str]:
    return [_HEAD,
            _row(f"H4, σ* = {cmp['target']:.0%}", cmp["h4"]),
            _row(f"Эталон: H3 в доле {cmp['fraction']:.2f}", cmp["benchmark"]),
            _row("H3 в полном размере", cmp["h3_full"]),
            _row("Держать", cmp["hold"]), ""]


def format_report(result: dict[str, Any], notes: str = "") -> str:
    main = result["by_target"][f"{PRIMARY_TARGET:.2f}"]
    c = result["criteria"]
    out = [
        "# H4 — размер от прогноза волатильности: результат", "",
        f"Спецификация: `reports/h4/SPEC.md` (sha256 `{result['spec_sha256']}`), "
        "заморожена до расчёта.", "",
        f"## Вердикт: `{result['verdict']}`", "",
        "**Это описание, а не доказательство:** запечатанного периода у семейства "
        "нет (SPEC §2).", "",
        f"- код: `{result['code_commit']}`",
        f"- данные: `{result['dataset_version']}` (те же файлы, что в H3)",
        "- испытания: " + ", ".join(f"σ*={float(t):.0%} `{i}`"
                                    for t, i in result["trial_ids"].items()), "",
        f"## Весь отрезок: {main['first_day']} → {main['last_day']}", ""]
    for key in result["by_target"]:
        out += _block(result["by_target"][key])
    out += ["### Критерии (σ* = 40%)", "",
            "| | Критерий | Значение | Выполнен |", "|---|---|---|---|",
            f"| D1 | просадка H4 ≤ {DRAWDOWN_RATIO} × просадки «держать» | "
            f"{main['h4']['max_drawdown'] * 100:.1f}% против "
            f"{main['hold']['max_drawdown'] * 100:.1f}% | {h3._mark(c['D1'])} |",
            f"| D2 | просадка H4 меньше просадки эталона | "
            f"{main['h4']['max_drawdown'] * 100:.1f}% против "
            f"{main['benchmark']['max_drawdown'] * 100:.1f}% | {h3._mark(c['D2'])} |",
            f"| D3 | итог H4 не меньше итога эталона | "
            f"{h3._pct(main['h4']['total_return'])} против "
            f"{h3._pct(main['benchmark']['total_return'])} | {h3._mark(c['D3'])} |",
            f"| D4 | плато: D2 при σ* = 30% и 50% | см. таблицы выше | "
            f"{h3._mark(c['D4'])} |", "",
            "## Описание (на вердикт не влияет)", ""]
    for sub in result["subperiods"]:
        out += [f"### {sub['first_day']} → {sub['last_day']}, σ* = 40%", ""] + _block(sub)
    for symbol, rep in result["replication"].items():
        out += [f"### {symbol}, {rep['first_day']} → {rep['last_day']}, σ* = 40%", ""]
        out += _block(rep)
    text = "\n".join(out) + "\n"
    return text + "\n" + notes.strip() + "\n" if notes.strip() else text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dir", default=os.path.join("data", "import", "tv"))
    parser.add_argument("--out", default=os.path.join("reports", "h4", "RESULT.md"))
    args = parser.parse_args(argv)
    try:
        result = run(args.dir)
    except (h3.InputError, tc.SeriesError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    notes = ""
    if os.path.exists(NOTES_PATH):
        with open(NOTES_PATH, encoding="utf-8") as fh:
            notes = fh.read()
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(format_report(result, notes))
    print(f"{result['verdict']} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
