"""H3: run the frozen daily trend rule and write the verdict.

    python -m tools.h3_evaluate --dir data/import/tv --out reports/h3/RESULT.md
    python -m tools.h3_evaluate --dir data/import/tv --out reports/h3/RESULT.md --open-holdout

Without `--open-holdout` the sealed stretch (SPEC §7) is not computed at all:
its returns are never formed. The flag is refused when the history verdict is
`H3_FAIL`, because the specification opens the seal only for a rule that
survived the history.

Input is a directory of canonical CSVs (`t,o,h,l,c`) with a `manifest.json`
written by `tools.tv_import`; each file's sha256 must match the manifest and
must appear in the committed `reports/h3/DATA.md`. Offline and read-only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from typing import Any

import numpy as np

from tools import trend_core as tc
from validation.trial_registry import (Evidence, TIER_COMMITTED_DOCUMENT,
                                       TrialIdentity, TrialRecord,
                                       TrialRegistry)

SPEC_PATH = os.path.join("reports", "h3", "SPEC.md")
DATA_DOC_PATH = os.path.join("reports", "h3", "DATA.md")
REGISTRY_PATH = os.path.join("reports", "h3", "trials.jsonl")
MANIFEST_NAME = "manifest.json"
NOTES_PATH = os.path.join("reports", "h3", "NOTES.md")

PRIMARY_SYMBOL = "BINANCE:BTCUSDT"
REPLICATION_SYMBOLS = ("BINANCE:ETHUSDT", "BINANCE:SOLUSDT")
TARGET_FAMILY = tc.TARGET_FAMILY
SPEC_FROZEN_AT = "2026-12-13T00:00:00+00:00"


class InputError(Exception):
    """The price files cannot be analysed as received."""


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def file_stem(symbol: str) -> str:
    return symbol.replace(":", "_") + "_1D"


# --- loading ---------------------------------------------------------------

def load_manifest(directory: str, data_doc: str | None = DATA_DOC_PATH,
                  ) -> dict[str, dict[str, Any]]:
    """Every listed file hashed and checked, twice: manifest and committed doc."""
    path = os.path.join(directory, MANIFEST_NAME)
    if not os.path.exists(path):
        raise InputError(f"{path} not found; run tools.tv_import first")
    with open(path, encoding="utf-8") as fh:
        manifest = json.load(fh)
    doc = None
    if data_doc is not None:
        if not os.path.exists(data_doc):
            raise InputError(
                f"{data_doc} not found; the hashes must be on record before "
                "anything is computed from the files")
        with open(data_doc, encoding="utf-8") as fh:
            doc = fh.read()
    for symbol, entry in manifest["files"].items():
        actual = sha256_file(os.path.join(directory, entry["name"]))
        if actual != entry["sha256"]:
            raise InputError(
                f"{entry['name']}: sha256 {actual} does not match the manifest")
        if doc is not None and actual not in doc:
            raise InputError(
                f"{entry['name']}: sha256 {actual} is not recorded in {data_doc}")
    return manifest["files"]


def load_bars(path: str) -> tc.Bars:
    cols: dict[str, list[float]] = {k: [] for k in ("t", "o", "h", "l", "c")}
    with open(path, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            for key in cols:
                cols[key].append(float(row[key]))
    try:
        return tc.make_bars(cols["t"], cols["o"], cols["h"], cols["l"], cols["c"])
    except tc.SeriesError as exc:
        raise InputError(f"{path}: {exc}") from exc


# --- registry --------------------------------------------------------------

def trial_identities(spec_path: str = SPEC_PATH) -> dict[int, TrialIdentity]:
    """One identity per grid point, bound to the specification's hash.

    Editing the specification changes every identity, so a rule changed after
    the freeze cannot be run under the trials declared for the original.
    """
    spec_sha = sha256_file(spec_path)
    return {n: TrialIdentity.build(
        research_objective="daily_trend_core", research_stage="H3",
        hypothesis="a daily close above its N-day mean is worth holding, "
                   "net of costs, beyond the exposure it implies",
        symbol="BTCUSDT", dataset_contract="tradingview_ohlcv_1d_v1",
        parameters={"sma_days": n, "primary": n == tc.PRIMARY_N},
        spec={"spec_sha256": spec_sha},
        criterion={"cost_per_side": tc.COST_PER_SIDE,
                   "holdout_start": tc.HOLDOUT_START,
                   "warmup_bars": tc.WARMUP_BARS,
                   "bootstrap": [tc.BOOTSTRAP_BLOCK, tc.BOOTSTRAP_RESAMPLES,
                                 tc.BOOTSTRAP_SEED],
                   "dsr_threshold": tc.DSR_THRESHOLD,
                   "drawdown_ratio": tc.DRAWDOWN_RATIO,
                   "shift_p_max": tc.SHIFT_P_MAX}) for n in tc.GRID}


def declare_trials(registry_path: str = REGISTRY_PATH,
                   spec_path: str = SPEC_PATH) -> tuple[TrialRegistry, dict[int, str]]:
    """SPEC §10: one declaration per grid point, before anything is computed.

    `created_at` is the day the specification was frozen, a constant, so a
    re-run replays the same three records instead of writing new ones.
    """
    spec_sha = sha256_file(spec_path)
    os.makedirs(os.path.dirname(registry_path) or ".", exist_ok=True)
    registry = TrialRegistry(registry_path)
    ids: dict[int, str] = {}
    for n, identity in trial_identities(spec_path).items():
        registry.declare(TrialRecord(
            identity=identity, created_at=SPEC_FROZEN_AT,
            target_family=TARGET_FAMILY,
            evidence=(Evidence(TIER_COMMITTED_DOCUMENT, spec_path,
                               f"sha256 {spec_sha}"),),
            notes=f"H3 grid point N={n}; declared before any price series "
                  "was loaded."))
        ids[n] = identity.trial_id
    return registry, ids


def _commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


# --- evaluation ------------------------------------------------------------

def evaluate_history(bars: tc.Bars, registry: TrialRegistry,
                     trial_id: str) -> dict[str, Any]:
    lo, hi = tc.history_bounds(bars)
    seg = tc.build_segment(bars, lo, hi)
    late = tc.build_segment(bars, lo, hi, grid=(tc.PRIMARY_N,), delay=2)
    criteria = tc.history_criteria(seg, registry=registry, trial_id=trial_id)
    return {
        "first_day": _day(bars.t[lo]), "last_day": _day(bars.t[hi - 1]),
        "criteria": criteria, "verdict": tc.history_verdict(criteria),
        "configs": {str(n): tc.describe(seg.net[n], seg.pos[n], seg.prev_pos[n])
                    for n in tc.GRID},
        "hold": tc.describe(seg.hold, np.ones(seg.r.size)),
        "by_year": tc.by_year(bars, seg),
        "cost_sensitivity": tc.cost_sensitivity(bars, lo, hi),
        "one_day_late": tc.describe(late.net[tc.PRIMARY_N], late.pos[tc.PRIMARY_N],
                                    late.prev_pos[tc.PRIMARY_N]),
        "selection_cv": tc.selection_cv(seg),
    }


def evaluate_holdout(bars: tc.Bars) -> dict[str, Any]:
    lo, hi = tc.holdout_bounds(bars)
    if hi - lo < 1:
        raise InputError("the series has no sealed days to open")
    seg = tc.build_segment(bars, lo, hi)
    return {
        "first_day": _day(bars.t[lo]), "last_day": _day(bars.t[hi - 1]),
        "criteria": tc.holdout_criteria(seg),
        "strategy": tc.describe(seg.net[tc.PRIMARY_N], seg.pos[tc.PRIMARY_N],
                                seg.prev_pos[tc.PRIMARY_N]),
        "hold": tc.describe(seg.hold, np.ones(seg.r.size)),
    }


def replicate(bars: tc.Bars, open_holdout: bool) -> dict[str, Any]:
    """SPEC §9: the same rule on another asset, described and nothing more."""
    out: dict[str, Any] = {}
    try:
        lo, hi = tc.history_bounds(bars)
    except tc.SeriesError as exc:
        return {"skipped": str(exc)}
    seg = tc.build_segment(bars, lo, hi, grid=(tc.PRIMARY_N,))
    out["history"] = {
        "first_day": _day(bars.t[lo]), "last_day": _day(bars.t[hi - 1]),
        "strategy": tc.describe(seg.net[tc.PRIMARY_N], seg.pos[tc.PRIMARY_N],
                                seg.prev_pos[tc.PRIMARY_N]),
        "hold": tc.describe(seg.hold, np.ones(seg.r.size)),
        "shift": tc.shift_control(seg.pos[tc.PRIMARY_N], seg.r),
    }
    if open_holdout:
        lo, hi = tc.holdout_bounds(bars)
        if hi - lo >= 1:
            hseg = tc.build_segment(bars, lo, hi, grid=(tc.PRIMARY_N,))
            out["holdout"] = {
                "first_day": _day(bars.t[lo]), "last_day": _day(bars.t[hi - 1]),
                "strategy": tc.describe(hseg.net[tc.PRIMARY_N], hseg.pos[tc.PRIMARY_N],
                                        hseg.prev_pos[tc.PRIMARY_N]),
                "hold": tc.describe(hseg.hold, np.ones(hseg.r.size)),
            }
    return out


def run(directory: str, *, open_holdout: bool = False,
        registry_path: str = REGISTRY_PATH, spec_path: str = SPEC_PATH,
        data_doc: str | None = DATA_DOC_PATH) -> dict[str, Any]:
    files = load_manifest(directory, data_doc)
    if PRIMARY_SYMBOL not in files:
        raise InputError(f"{PRIMARY_SYMBOL} is not in the manifest")
    dataset_version = hashlib.sha256(json.dumps(
        {s: e["sha256"] for s, e in sorted(files.items())},
        sort_keys=True).encode()).hexdigest()
    registry, trial_ids = declare_trials(registry_path, spec_path)
    started = datetime.now(timezone.utc).isoformat()

    bars = load_bars(os.path.join(directory, files[PRIMARY_SYMBOL]["name"]))
    history = evaluate_history(bars, registry, trial_ids[tc.PRIMARY_N])
    result: dict[str, Any] = {
        "code_commit": _commit(), "dataset_version": dataset_version,
        "spec_sha256": sha256_file(spec_path), "trial_ids": trial_ids,
        "inputs": {s: {k: e[k] for k in ("name", "sha256", "rows", "first_day",
                                         "last_day") if k in e}
                   for s, e in sorted(files.items())},
        "history": history, "holdout": None, "holdout_opened": False,
        "verdict": history["verdict"],
    }
    if open_holdout:
        if history["verdict"] == tc.H3_FAIL:
            raise InputError(
                "the history verdict is H3_FAIL; SPEC §7 does not open the "
                "sealed stretch for a rule that failed on the history")
        holdout = evaluate_holdout(bars)
        result["holdout"] = holdout
        result["holdout_opened"] = True
        result["verdict"] = tc.final_verdict(history["verdict"], holdout["criteria"])

    result["replication"] = {
        s: replicate(load_bars(os.path.join(directory, files[s]["name"])),
                     open_holdout)
        for s in REPLICATION_SYMBOLS if s in files}

    crit = history["criteria"]
    for n, trial_id in trial_ids.items():
        cfg = history["configs"][str(n)]
        summary: dict[str, Any] = {
            "segment": "history+holdout" if open_holdout else "history",
            "mean_daily": cfg["mean_daily"], "sharpe_annual": cfg["sharpe_annual"],
            "max_drawdown": cfg["max_drawdown"]}
        if n == tc.PRIMARY_N:
            summary.update({"verdict": result["verdict"], "ci": crit["ci"],
                            "dsr": crit["dsr"],
                            "shift_p": crit["shift"]["p_value"]})
        registry.record_execution(
            trial_id, code_commit=result["code_commit"],
            dataset_version=dataset_version, started_at=started,
            run_seed=tc.BOOTSTRAP_SEED, outcome_summary=summary)
    return result


# --- report ----------------------------------------------------------------

def _day(ts: Any) -> str:
    return datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%d")


def _pct(x: float, digits: int = 1) -> str:
    return f"{x * 100:+.{digits}f}%"


def _mark(flag: Any) -> str:
    return "—" if flag is None else ("да" if flag else "нет")


_ROW_HEAD = ("| | Дней | Итог | CAGR | Sharpe (год) | Макс. просадка | "
             "В рынке | Кругов |\n|---|---|---|---|---|---|---|---|")


def _row(label: str, d: dict[str, Any]) -> str:
    return (f"| {label} | {d['days']} | {_pct(d['total_return'])} | "
            f"{_pct(d['cagr'])} | {d['sharpe_annual']:.2f} | "
            f"{d['max_drawdown'] * 100:.1f}% | {d['time_in_market'] * 100:.0f}% | "
            f"{d['round_trips']} |")


def format_report(result: dict[str, Any], notes: str = "") -> str:
    """The numbers, then — verbatim — whatever was written by hand about them."""
    h = result["history"]
    c = h["criteria"]
    sh = c["shift"]
    out = [
        "# H3 — дневное трендовое ядро: результат", "",
        f"Спецификация: `reports/h3/SPEC.md` (sha256 `{result['spec_sha256']}`), "
        "заморожена до расчёта.", "",
        f"## Вердикт: `{result['verdict']}`", "",
        ("Печать открыта." if result["holdout_opened"] else
         "**Печать не открыта.** Вердикт — по истории; запечатанный отрезок "
         "не считался."), "",
        f"- код: `{result['code_commit']}`",
        f"- данные: `{result['dataset_version']}`",
    ]
    out += [f"  - `{e['name']}` — {e.get('rows', '?')} строк, "
            f"{e.get('first_day', '?')} → {e.get('last_day', '?')}, sha256 `{e['sha256']}`"
            for e in result["inputs"].values()]
    out += [f"- испытания: " + ", ".join(
        f"N={n} `{t}`" for n, t in result["trial_ids"].items()), "",
        f"## История: {h['first_day']} → {h['last_day']}", "", _ROW_HEAD]
    for n in tc.GRID:
        label = f"N = {n}" + (" (основная)" if n == tc.PRIMARY_N else "")
        out.append(_row(label, h["configs"][str(n)]))
    out += [_row("Держать", h["hold"]), "",
            "### Критерии (N = 100)", "",
            "| | Критерий | Значение | Выполнен |", "|---|---|---|---|",
            f"| C1 | нижняя граница 95% интервала среднего дневного результата > 0 | "
            f"среднее {c['mean_daily'] * 1e4:+.2f} б.п./день, интервал "
            f"[{c['ci'][0] * 1e4:+.2f}; {c['ci'][1] * 1e4:+.2f}] | {_mark(c['C1'])} |",
            f"| C2 | deflated Sharpe ≥ {tc.DSR_THRESHOLD} | {c['dsr']:.4f} "
            f"(испытаний в семействе: {c['dsr_trials']}) | {_mark(c['C2'])} |",
            f"| C3 | просадка ≤ {tc.DRAWDOWN_RATIO} × просадки «держать» | "
            f"{c['max_drawdown'] * 100:.1f}% против {c['hold_max_drawdown'] * 100:.1f}% "
            f"(порог {c['hold_max_drawdown'] * tc.DRAWDOWN_RATIO * 100:.1f}%) | {_mark(c['C3'])} |",
            f"| C4 | сдвиговый контроль, p ≤ {tc.SHIFT_P_MAX} | p = {sh['p_value']:.4f} "
            f"({sh['shifts_at_least_observed']} из {sh['n_shifts']} сдвигов не хуже) | "
            f"{_mark(c['C4'])} |",
            "| C5 | плато: N = 50 и N = 200 в плюсе, просадка меньше «держать» | "
            + "; ".join(f"N={n}: {v['mean_daily'] * 1e4:+.2f} б.п./день, просадка "
                        f"{v['max_drawdown'] * 100:.1f}%" for n, v in c["plateau"].items())
            + f" | {_mark(c['C5'])} |", "",
            f"Вердикт на истории: `{h['verdict']}`.", ""]

    if result["holdout_opened"]:
        ho = result["holdout"]
        hc = ho["criteria"]
        out += [f"## Печать: {ho['first_day']} → {ho['last_day']}", "", _ROW_HEAD,
                _row("N = 100", ho["strategy"]), _row("Держать", ho["hold"]), "",
                "| | Критерий | Значение | Выполнен |", "|---|---|---|---|",
                f"| S1 | итог стратегии > 0, если «держать» в плюсе; иначе выше «держать» | "
                f"{_pct(hc['total_return'])} против {_pct(hc['hold_total_return'])} | "
                f"{_mark(hc['S1'])} |",
                f"| S2 | просадка ≤ {tc.DRAWDOWN_RATIO} × просадки «держать» "
                f"(если она ≥ {tc.HOLDOUT_MIN_HOLD_DRAWDOWN * 100:.0f}%) | "
                f"{hc['max_drawdown'] * 100:.1f}% против {hc['hold_max_drawdown'] * 100:.1f}% | "
                f"{_mark(hc['S2'])} |", ""]

    out += ["## Описание (на вердикт не влияет)", "",
            "### По годам, N = 100", "",
            "| Год | Дней | Стратегия | Держать (без издержек) | В рынке |",
            "|---|---|---|---|---|"]
    out += [f"| {r['year']} | {r['days']} | {_pct(r['strategy'])} | {_pct(r['hold'])} | "
            f"{r['time_in_market'] * 100:.0f}% |" for r in h["by_year"]]
    out += ["", "### Чувствительность к издержкам, N = 100", "",
            "| Множитель издержек | Среднее, б.п./день | Итог | Sharpe (год) |",
            "|---|---|---|---|"]
    out += [f"| ×{r['multiplier']:g} | {r['mean_daily'] * 1e4:+.2f} | "
            f"{_pct(r['total_return'])} | {r['sharpe_annual']:.2f} |"
            for r in h["cost_sensitivity"]]
    late = h["one_day_late"]
    cv = h["selection_cv"]
    out += ["", "### Исполнение с опозданием на день, N = 100", "", _ROW_HEAD,
            _row("На день позже", late), "",
            "### Выбор N по обучающей части", "",
            f"- разбиений: {cv['n_splits']}; выбор по обучающей части: " + ", ".join(
                f"N={n} — {k} раз" for n, k in cv["picked"].items()),
            f"- среднее по путям на тесте: {cv['paths']['mean'] * 1e4:+.2f} б.п./день "
            f"(мин. {cv['paths']['min'] * 1e4:+.2f}, макс. {cv['paths']['max'] * 1e4:+.2f}; "
            f"путей {cv['paths']['n_paths']}, пути делят обучающие данные — разброс занижен)",
            f"- PBO: {cv['pbo']:.2f}", ""]

    if result["replication"]:
        out += ["### Повтор без подстройки, N = 100", ""]
        for symbol, rep in result["replication"].items():
            if "skipped" in rep:
                out += [f"**{symbol}** — пропущен: {rep['skipped']}", ""]
                continue
            hist = rep["history"]
            out += [f"**{symbol}**, история {hist['first_day']} → {hist['last_day']}; "
                    f"сдвиговый контроль p = {hist['shift']['p_value']:.4f}", "",
                    _ROW_HEAD, _row("N = 100", hist["strategy"]),
                    _row("Держать", hist["hold"]), ""]
            if "holdout" in rep:
                ho = rep["holdout"]
                out += [f"Печать {ho['first_day']} → {ho['last_day']}", "", _ROW_HEAD,
                        _row("N = 100", ho["strategy"]), _row("Держать", ho["hold"]), ""]
    text = "\n".join(out) + "\n"
    return text + "\n" + notes.strip() + "\n" if notes.strip() else text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dir", default=os.path.join("data", "import", "tv"))
    parser.add_argument("--out", default=os.path.join("reports", "h3", "RESULT.md"))
    parser.add_argument("--json", default=None, help="also dump the raw numbers")
    parser.add_argument("--open-holdout", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = run(args.dir, open_holdout=args.open_holdout)
    except InputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    notes = ""
    if os.path.exists(NOTES_PATH):
        with open(NOTES_PATH, encoding="utf-8") as fh:
            notes = fh.read()
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(format_report(result, notes))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=1, default=float)
    print(f"{result['verdict']} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
