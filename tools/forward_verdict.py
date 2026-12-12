"""FWD-1: did the live bot's ENTER decisions make money after costs?

Executes `reports/forward/SPEC.md` and nothing else. Every rule below —
population, one position per profile, costs, the interval, the thresholds of
the verdict — is fixed in that document, which was committed before the
production data reached the research environment. This file was written at
the same time, against synthetic rows only, for the same reason: the analysis
must not be shaped by the result it produces.

Offline and read-only. Input is a directory holding what `/export db` and
`/export market` sent; nothing is fetched and nothing is written to the bot's
database.

    python -m tools.forward_verdict --dir data/import --out reports/forward/RESULT.md
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd

from analyzer.realized_r import classify
from validation.funding import FundingError, FundingSeries
from validation.trade_costs import FUNDING_NOT_MODELLED, trade_costs
from validation.trial_registry import (Evidence, TIER_COMMITTED_DOCUMENT,
                                       TrialIdentity, TrialRecord,
                                       TrialRegistry)

SPEC_PATH = os.path.join("reports", "forward", "SPEC.md")
REGISTRY_PATH = os.path.join("reports", "forward", "trials.jsonl")

# --- frozen by SPEC.md; changing any of these is a new trial ----------------
PROFILES = ("SWING", "INTRADAY", "POSITIONAL")
NEW_ENGINE_VERSIONS = frozenset({"2026-12-audit-1"})
HORIZON = timedelta(hours=72)
TAKER_FEE_PCT = 0.05
SLIPPAGE_PCT = 0.03
MIN_TRADES = 30
CONFIDENCE = 0.95
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20261212
MAX_UNFUNDED_SHARE = 0.20

INSUFFICIENT_DATA = "INSUFFICIENT_DATA"
EDGE_SUPPORTED = "EDGE_SUPPORTED"
NOT_PROVEN = "NOT_PROVEN"
NEGATIVE = "NEGATIVE"


class InputError(Exception):
    """The export cannot be analysed as received."""


# --- loading ---------------------------------------------------------------

def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verified_files(directory: str) -> dict[str, dict[str, Any]]:
    """name -> manifest entry, for every file that matches its manifest.

    A file present in a manifest but missing, or whose bytes differ, stops the
    run: analysing something other than what the bot sent is not an option.
    """
    manifests = sorted(f for f in os.listdir(directory)
                       if f.startswith("manifest_") and f.endswith(".json"))
    if not manifests:
        raise InputError(f"no manifest_*.json in {directory}")
    entries: dict[str, dict[str, Any]] = {}
    for manifest in manifests:
        with open(os.path.join(directory, manifest), encoding="utf-8") as fh:
            body = json.load(fh)
        for entry in body.get("files", []):
            path = os.path.join(directory, entry["name"])
            if not os.path.exists(path):
                raise InputError(f"{entry['name']} is listed in {manifest} but missing")
            actual = sha256_file(path)
            if actual != entry["sha256"]:
                raise InputError(
                    f"{entry['name']}: sha256 {actual[:16]} does not match the "
                    f"manifest ({entry['sha256'][:16]})")
            entries[entry["name"]] = {**entry, "manifest": manifest}
    return entries


def read_csv_gz(path: str) -> list[dict[str, str]]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def read_table(directory: str, files: dict[str, dict[str, Any]],
               stem: str) -> list[dict[str, str]]:
    """A table that may have been sent in parts, in order."""
    names = sorted(n for n in files
                   if n == f"{stem}.csv.gz" or n.startswith(f"{stem}.part"))
    rows: list[dict[str, str]] = []
    for name in names:
        rows.extend(read_csv_gz(os.path.join(directory, name)))
    return rows


def _num(value: Any) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def _flag(value: Any) -> bool:
    return str(value).strip().lower() in ("true", "t", "1")


def _time(value: Any) -> pd.Timestamp | None:
    if value is None or value == "":
        return None
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def parse_forecast(row: dict[str, str]) -> dict[str, Any]:
    levels = row.get("take_profit_levels") or ""
    try:
        parsed = json.loads(levels) if levels else []
        if isinstance(parsed, str):  # JSONB that arrived double-encoded
            parsed = json.loads(parsed)
    except ValueError:
        parsed = []
    return {
        "id": int(row["id"]),
        "analysis_type": (row.get("analysis_type") or "").upper() or None,
        "analysis_status": row.get("analysis_status") or None,
        "candidate_direction": row.get("candidate_direction") or None,
        "decision_time": _time(row.get("decision_time")),
        "stop_loss": _num(row.get("stop_loss")),
        "take_profit_levels": parsed or [],
        "executable_price_at_decision": _num(row.get("executable_price_at_decision")),
        "signal_close_price": _num(row.get("signal_close_price")),
        "long_score": _num(row.get("long_score")),
        "short_score": _num(row.get("short_score")),
        "market_regime": row.get("market_regime") or None,
        "strategy_version": row.get("strategy_version") or None,
    }


def parse_outcome(row: dict[str, str]) -> dict[str, Any]:
    return {
        "forecast_id": int(row["forecast_id"]),
        "reference_price": _num(row.get("reference_price")),
        "return_72h": _num(row.get("return_72h")),
        "tp1_hit": _flag(row.get("tp1_hit")),
        "tp2_hit": _flag(row.get("tp2_hit")),
        "stop_hit": _flag(row.get("stop_hit")),
        "resolved": _flag(row.get("resolved")),
    }


def load_klines(rows: list[dict[str, str]]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    for col in ("open_time", "close_time"):
        df[col] = pd.to_datetime(df[col], utc=True)
    for col in ("high", "low", "close"):
        df[col] = pd.to_numeric(df[col])
    return df.sort_values("open_time").reset_index(drop=True)


def load_funding(rows: list[dict[str, str]], symbol: str,
                 venue: str) -> FundingSeries | None:
    if not rows:
        return None
    return FundingSeries.from_records(
        [int(r["funding_time"]) for r in rows],
        [float(r["funding_rate"]) for r in rows], symbol=symbol, exchange=venue)


# --- SPEC §3: population ---------------------------------------------------

def candidates(forecasts: list[dict[str, Any]],
               outcomes: dict[int, dict[str, Any]],
               new_engine: bool = False) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Rows that pass §3.1–§3.4, and a count of why the others did not."""
    kept: list[dict[str, Any]] = []
    dropped: dict[str, int] = {}

    def drop(reason: str) -> None:
        dropped[reason] = dropped.get(reason, 0) + 1

    for fc in forecasts:
        if fc["analysis_type"] not in PROFILES:
            drop(f"profile_{(fc['analysis_type'] or 'unknown').lower()}")
            continue
        is_new = fc["strategy_version"] in NEW_ENGINE_VERSIONS
        if is_new != new_engine:
            drop("other_engine_version")
            continue
        gross, kind = classify(fc, outcomes.get(fc["id"]))
        if gross is None:
            drop(kind)
            continue
        if fc["decision_time"] is None:
            drop("none_no_decision_time")
            continue
        ref = outcomes[fc["id"]]["reference_price"] or fc["executable_price_at_decision"]
        kept.append({**fc, "gross_r": float(gross), "kind": kind,
                     "reference_price": float(ref)})
    return kept, dropped


def exit_time(trade: dict[str, Any], klines: pd.DataFrame) -> tuple[pd.Timestamp, bool]:
    """(when the position was closed, whether candles covered the interval).

    The close of the first 1H candle after the decision in which the stop or
    TP2 was touched, stop first within a candle; otherwise decision + 72h.
    """
    start = trade["decision_time"]
    limit = start + HORIZON
    if klines is None or len(klines) == 0:
        return limit, False
    window = klines[(klines["close_time"] > start) & (klines["open_time"] < limit)]
    if len(window) == 0:
        return limit, False
    long = trade["candidate_direction"] == "long"
    stop = trade["stop_loss"]
    levels = trade["take_profit_levels"]
    tp2 = float(levels[1]) if len(levels) > 1 and levels[1] else None
    for high, low, close in zip(window["high"], window["low"], window["close_time"]):
        if (low <= stop) if long else (high >= stop):
            return min(close, limit), True
        if tp2 is not None and ((high >= tp2) if long else (low <= tp2)):
            return min(close, limit), True
    covered = window["close_time"].iloc[-1] >= limit - timedelta(hours=1)
    return limit, bool(covered)


def one_position_per_profile(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """§3: a row is taken only if the previous taken row of its profile has
    closed by its decision time. Rows must carry `exit_time`."""
    taken: list[dict[str, Any]] = []
    busy_until: dict[str, pd.Timestamp] = {}
    for row in sorted(rows, key=lambda r: (r["decision_time"], r["id"])):
        profile = row["analysis_type"]
        if profile in busy_until and row["decision_time"] < busy_until[profile]:
            continue
        taken.append(row)
        busy_until[profile] = row["exit_time"]
    return taken


# --- SPEC §4: metric -------------------------------------------------------

def net_r(trade: dict[str, Any], funding: FundingSeries | None) -> dict[str, Any]:
    kwargs = dict(
        entry_price=trade["reference_price"],
        risk_distance=abs(trade["reference_price"] - trade["stop_loss"]),
        side=trade["candidate_direction"], entry_time=trade["decision_time"],
        exit_time=trade["exit_time"], gross_r=trade["gross_r"],
        taker_fee_pct=TAKER_FEE_PCT, slippage_pct=SLIPPAGE_PCT)
    try:
        if funding is None:
            raise FundingError("no funding series")
        costs = trade_costs(funding=funding, **kwargs)
    except FundingError:
        costs = trade_costs(funding=FUNDING_NOT_MODELLED, **kwargs)
    return {"net_r": costs.net_r, "transaction_r": costs.transaction_r,
            "funding_r": costs.funding_r if costs.funding_modelled else None,
            "funding_modelled": costs.funding_modelled}


# --- SPEC §5: interval and verdict -----------------------------------------

def week_of(ts: pd.Timestamp) -> str:
    iso = ts.isocalendar()
    return f"{iso[0]}-W{iso[1]:02d}"


def cluster_bootstrap_ci(values: list[float], clusters: list[str],
                         resamples: int = BOOTSTRAP_RESAMPLES,
                         seed: int = BOOTSTRAP_SEED,
                         confidence: float = CONFIDENCE) -> tuple[float, float] | None:
    """Percentile interval for the mean, resampling whole clusters.

    Trades of one calendar week move together (SWING and POSITIONAL read the
    same candles), so the week, not the trade, is the unit that is redrawn.
    None when there is a single cluster: one week has no between-week spread.
    """
    groups: dict[str, list[float]] = {}
    for value, cluster in zip(values, clusters):
        groups.setdefault(cluster, []).append(value)
    if len(groups) < 2:
        return None
    sums = np.array([sum(v) for v in groups.values()])
    counts = np.array([len(v) for v in groups.values()])
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(sums), size=(resamples, len(sums)))
    means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    tail = (1.0 - confidence) / 2.0
    return float(np.quantile(means, tail)), float(np.quantile(means, 1.0 - tail))


def verdict(n: int, interval: tuple[float, float] | None) -> str:
    if n < MIN_TRADES or interval is None:
        return INSUFFICIENT_DATA
    low, high = interval
    if low > 0:
        return EDGE_SUPPORTED
    if high <= 0:
        return NEGATIVE
    return NOT_PROVEN


def summarise(trades: list[dict[str, Any]]) -> dict[str, Any]:
    values = [t["net_r"] for t in trades]
    n = len(values)
    if n == 0:
        return {"n": 0, "mean_net_r": None, "ci": None, "mean_gross_r": None,
                "win_share": None, "weeks": 0}
    interval = cluster_bootstrap_ci(values, [week_of(t["decision_time"]) for t in trades])
    return {
        "n": n,
        "mean_net_r": float(np.mean(values)),
        "total_net_r": float(np.sum(values)),
        "mean_gross_r": float(np.mean([t["gross_r"] for t in trades])),
        "win_share": float(np.mean([v > 0 for v in values])),
        "weeks": len({week_of(t["decision_time"]) for t in trades}),
        "ci": interval,
    }


# --- pipeline --------------------------------------------------------------

def evaluate(forecasts: list[dict[str, Any]], outcomes: dict[int, dict[str, Any]],
             klines: pd.DataFrame, funding: FundingSeries | None,
             new_engine: bool = False) -> dict[str, Any]:
    """Everything from parsed rows to the verdict, for one engine generation."""
    rows, dropped = candidates(forecasts, outcomes, new_engine)
    uncovered = 0
    for row in rows:
        row["exit_time"], covered = exit_time(row, klines)
        uncovered += not covered
    taken = one_position_per_profile(rows)
    for trade in taken:
        trade.update(net_r(trade, funding))
    for row in rows:
        if "net_r" not in row:
            row.update(net_r(row, funding))

    primary = summarise(taken)
    unfunded = sum(1 for t in taken if not t["funding_modelled"])
    score_of = lambda t: (t["long_score"] if t["candidate_direction"] == "long"  # noqa: E731
                          else t["short_score"])

    def split(key) -> dict[str, Any]:
        groups: dict[str, list[dict[str, Any]]] = {}
        for trade in taken:
            groups.setdefault(str(key(trade)), []).append(trade)
        return {name: summarise(group) for name, group in sorted(groups.items())}

    def bucket(trade) -> str:
        score = score_of(trade)
        if score is None:
            return "unknown"
        return "<8" if score < 8 else "8-9" if score < 10 else ">=10"

    return {
        "forecasts_total": len(forecasts),
        "candidates": len(rows),
        "dropped": dict(sorted(dropped.items())),
        "overlapping_dropped": len(rows) - len(taken),
        "exit_time_without_candles": uncovered,
        "primary": primary,
        "verdict": verdict(primary["n"], primary["ci"]),
        "unfunded_trades": unfunded,
        "funding_not_accounted": bool(
            taken and unfunded / len(taken) > MAX_UNFUNDED_SHARE),
        "descriptive": {
            "by_profile": split(lambda t: t["analysis_type"]),
            "by_direction": split(lambda t: t["candidate_direction"]),
            "by_score": split(bucket),
            "by_regime": split(lambda t: t["market_regime"] or "unknown"),
            "by_exit": split(lambda t: t["kind"]),
            "without_one_position_rule": summarise(rows),
        },
    }


def _commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def declare_trial(registry_path: str = REGISTRY_PATH) -> tuple[TrialRegistry, str]:
    """§7: the trial is on record, with the spec's hash, before any metric.

    `created_at` is the day the specification was frozen, a constant: a
    declaration is immutable, and re-running the tool must replay the same
    record rather than try to write a second one.
    """
    spec_sha = sha256_file(SPEC_PATH)
    identity = TrialIdentity.build(
        research_objective="forward_expectancy_of_enter_decisions",
        research_stage="FWD-1",
        hypothesis="mean net R of live ENTER decisions is above zero",
        symbol="BTCUSDT", dataset_contract="telegram_export_v1",
        spec={"spec_sha256": spec_sha},
        criterion={"min_trades": MIN_TRADES, "confidence": CONFIDENCE,
                   "resamples": BOOTSTRAP_RESAMPLES, "seed": BOOTSTRAP_SEED,
                   "taker_fee_pct": TAKER_FEE_PCT, "slippage_pct": SLIPPAGE_PCT})
    os.makedirs(os.path.dirname(registry_path), exist_ok=True)
    registry = TrialRegistry(registry_path)
    registry.declare(TrialRecord(
        identity=identity, created_at="2026-12-12T00:00:00+00:00",
        target_family="futures_confluence_forward",
        evidence=(Evidence(TIER_COMMITTED_DOCUMENT, SPEC_PATH,
                           f"sha256 {spec_sha}"),),
        notes="Forward verdict on the production record; criterion frozen "
              "before the export was received."))
    return registry, identity.trial_id


def _pick(files: dict[str, dict[str, Any]], prefix: str, symbol: str,
          suffix: str = "") -> tuple[str | None, str | None]:
    for name, entry in sorted(files.items()):
        if name.startswith(prefix) and f"_{symbol}{suffix}" in name:
            return name, entry.get("venue")
    return None, None


def run(directory: str, registry_path: str = REGISTRY_PATH) -> dict[str, Any]:
    files = verified_files(directory)
    dataset_version = hashlib.sha256(json.dumps(
        {n: e["sha256"] for n, e in sorted(files.items())},
        sort_keys=True).encode()).hexdigest()
    registry, trial_id = declare_trial(registry_path)
    started = datetime.now(timezone.utc).isoformat()

    forecasts = [parse_forecast(r) for r in read_table(directory, files, "forecasts")]
    outcomes = {o["forecast_id"]: o for o in map(
        parse_outcome, read_table(directory, files, "forecast_outcomes"))}
    symbol = "BTCUSDT"
    kl_name, kl_venue = _pick(files, "klines_", symbol, "_1h")
    fd_name, fd_venue = _pick(files, "funding_", symbol)
    klines = load_klines(read_csv_gz(os.path.join(directory, kl_name))) if kl_name \
        else pd.DataFrame()
    funding = load_funding(read_csv_gz(os.path.join(directory, fd_name)),
                           symbol, fd_venue or "unknown") if fd_name else None

    result = {
        "trial_id": trial_id, "spec_sha256": sha256_file(SPEC_PATH),
        "dataset_version": dataset_version, "code_commit": _commit(),
        "inputs": {n: e["sha256"] for n, e in sorted(files.items())},
        "klines_venue": kl_venue, "funding_venue": fd_venue,
        "old_engine": evaluate(forecasts, outcomes, klines, funding, False),
        "new_engine": evaluate(forecasts, outcomes, klines, funding, True),
    }
    primary = result["old_engine"]["primary"]
    registry.record_execution(
        trial_id, code_commit=result["code_commit"],
        dataset_version=dataset_version, started_at=started,
        run_seed=BOOTSTRAP_SEED,
        outcome_summary={"verdict": result["old_engine"]["verdict"],
                         "n": primary["n"], "mean_net_r": primary["mean_net_r"],
                         "ci": primary["ci"]})
    return result


# --- report ----------------------------------------------------------------

def _line(label: str, s: dict[str, Any]) -> str:
    if not s["n"]:
        return f"| {label} | 0 | — | — | — | — |"
    ci = "—" if s["ci"] is None else f"{s['ci'][0]:+.3f} … {s['ci'][1]:+.3f}"
    return (f"| {label} | {s['n']} | {s['mean_net_r']:+.3f} | {ci} | "
            f"{s['mean_gross_r']:+.3f} | {s['win_share'] * 100:.0f}% |")


_HEAD = ("| Срез | Сделок | Ср. net R | 95% интервал | Ср. gross R | Плюсовых |\n"
         "|---|---|---|---|---|---|")

_MEANING = {
    INSUFFICIENT_DATA: "сделок меньше порога — преимущество не показано и не опровергнуто.",
    EDGE_SUPPORTED: "нижняя граница интервала выше нуля — не опровергнуто на форварде.",
    NOT_PROVEN: "интервал включает ноль — преимущество не показано.",
    NEGATIVE: "весь интервал не выше нуля — решения ENTER убыточны после издержек.",
}


def format_report(result: dict[str, Any]) -> str:
    old = result["old_engine"]
    out = [
        "# FWD-1 — форвард-вердикт по confluence-движку: результат", "",
        f"**Вердикт: `{old['verdict']}`** — {_MEANING[old['verdict']]}", "",
        f"- спецификация: `{SPEC_PATH}`, sha256 `{result['spec_sha256']}`",
        f"- испытание: `{result['trial_id']}`; код: `{result['code_commit']}`",
        f"- данные: `{result['dataset_version']}` (свечи: {result['klines_venue']}, "
        f"funding: {result['funding_venue']})", "",
    ]
    if old["funding_not_accounted"]:
        out += ["> **Funding не учтён** более чем у 20% сделок: чистый результат "
                "завышен на его величину.", ""]
    out += ["## Первичная величина", "", _HEAD, _line("Все профили", old["primary"]), "",
            f"Сделок без funding: {old['unfunded_trades']}. Недель в выборке: "
            f"{old['primary']['weeks']}.", "",
            "## Как получилась выборка", "",
            f"- строк прогнозов всего: {old['forecasts_total']}",
            f"- прошли отбор §3.1–3.4: {old['candidates']}",
            f"- отброшено правилом «одна позиция на профиль»: {old['overlapping_dropped']}",
            f"- момент выхода без свечей (взято +72 ч): {old['exit_time_without_candles']}",
            "", "| Причина исключения | Строк |", "|---|---|"]
    out += [f"| {reason} | {count} |" for reason, count in old["dropped"].items()]
    out += ["", "## Описательные срезы (вердикт не меняют)"]
    titles = {"by_profile": "По профилям", "by_direction": "По направлению",
              "by_score": "По score", "by_regime": "По режиму рынка",
              "by_exit": "По типу выхода"}
    for key, title in titles.items():
        out += ["", f"### {title}", "", _HEAD]
        out += [_line(name, s) for name, s in old["descriptive"][key].items()]
    out += ["", "### Без правила «одна позиция»", "", _HEAD,
            _line("Все кандидаты", old["descriptive"]["without_one_position_rule"]),
            "", "## Новая версия движка (в вердикт не входит)", "", _HEAD,
            _line("2026-12-audit-1", result["new_engine"]["primary"]), "",
            "## Входные файлы", "", "| Файл | sha256 |", "|---|---|"]
    out += [f"| {name} | `{sha}` |" for name, sha in result["inputs"].items()]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dir", default=os.path.join("data", "import"))
    parser.add_argument("--out", default=os.path.join("reports", "forward", "RESULT.md"))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = run(args.dir)
    except InputError as exc:
        print(f"input error: {exc}", file=sys.stderr)
        return 2
    report = format_report(result)
    if args.out:
        with io.open(args.out, "w", encoding="utf-8") as fh:
            fh.write(report)
    print(json.dumps(result, default=str, ensure_ascii=False, indent=2)
          if args.json else report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
