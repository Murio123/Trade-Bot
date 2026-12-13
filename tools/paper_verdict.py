"""PT-1: the verdict on 180 days of paper trading.

Executes `reports/paper/SPEC.md` §7 and nothing else. Written before the
first paper decision existed and tested on synthetic rows only, for the same
reason as every other calculator here: the analysis must not be shaped by the
result it produces.

Offline and read-only. Input is a directory holding what `/export db` and
`/export market` sent.

    python -m tools.paper_verdict --dir data/import --out reports/paper/RESULT.md
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date, datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd

from paper import engine, rule
from paper.runner import SYMBOL
from tools.forward_verdict import (InputError, _flag, _num, _pick, _time,
                                   read_table, verified_files)

SPEC_PATH = os.path.join("reports", "paper", "SPEC.md")
NOTES_PATH = os.path.join("reports", "paper", "NOTES.md")

# --- frozen by SPEC.md §7 ----------------------------------------------------
MIN_ROWS = 171                       # P1: of 180 days
MIN_ON_TIME_SHARE = 0.95             # P1
MAX_STATE_MISMATCHES = 2             # P1
HOLD_DRAWDOWN_FLOOR = 0.20           # P2: below this the ratio is not asked
DRAWDOWN_RATIO = 0.5                 # P2
MAX_EXECUTION_GAP = 0.01             # P4: one percentage point

PT_PASS = "PT_PASS"
PT_FAIL = "PT_FAIL"
PT_INVALID = "PT_INVALID"
NOT_FINISHED = "NOT_FINISHED"        # not a verdict: the 180 days are not over


# --- loading -----------------------------------------------------------------

def parse_row(row: dict[str, str]) -> dict[str, Any]:
    return {
        "strategy": row.get("strategy"), "symbol": row.get("symbol"),
        "decision_day": date.fromisoformat(str(row["decision_day"])[:10]),
        "decided_at": _time(row["decided_at"]).to_pydatetime(),
        "venue": row.get("venue") or None,
        "state": int(float(row["state"])),
        "weight": float(row["weight"]),
        "exec_price": float(row["exec_price"]),
        "equity": _num(row.get("equity")),
        "stopped": _flag(row.get("stopped")),
    }


def ledger(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    parsed = [parse_row(r) for r in rows
              if r.get("strategy") == engine.STRATEGY and r.get("symbol") == SYMBOL]
    parsed.sort(key=lambda r: r["decision_day"])
    days = [r["decision_day"] for r in parsed]
    if len(set(days)) != len(days):
        raise InputError("paper_decisions holds two rows for one day")
    return parsed


def daily_candles(rows: list[dict[str, str]]) -> pd.DataFrame:
    """Daily candles indexed by their UTC day, oldest first."""
    df = pd.DataFrame(rows)
    if df.empty:
        raise InputError("the daily candle file is empty")
    df["open_time"] = pd.to_datetime(df["open_time"], utc=True)
    for col in ("open", "close"):
        df[col] = pd.to_numeric(df[col])
    df = df.sort_values("open_time").drop_duplicates("open_time")
    df["day"] = [ts.date() for ts in df["open_time"]]
    return df.set_index("day")[["open", "close"]]


# --- the criteria --------------------------------------------------------------

def period_is_over(rows: list[dict[str, Any]], candles: pd.DataFrame) -> bool:
    """True once the candle that opens after day 180 is in the export."""
    if not rows:
        return False
    after = rows[0]["decision_day"] + timedelta(days=engine.PERIOD_DAYS)
    return after in candles.index


def recomputed_state(day: date, candles: pd.DataFrame) -> int | None:
    """The state of `day` from the exported candles; None if it cannot be had."""
    if day not in candles.index:
        return None
    history = candles.loc[:day]
    tail = history.iloc[-rule.SMA_DAYS:]
    if len(tail) < rule.SMA_DAYS:
        return None
    first = tail.index[0]
    if (day - first).days != rule.SMA_DAYS - 1:
        return None                                    # a hole in the window
    return int(rule.sma_state(tail["close"].to_numpy(), rule.SMA_DAYS)[-1])


def integrity(rows: list[dict[str, Any]], candles: pd.DataFrame) -> dict[str, Any]:
    """P1."""
    on_time = 0
    for r in rows:
        lag = r["decided_at"] - engine._day_close(r["decision_day"])
        if timedelta(0) <= lag <= engine.ON_TIME:
            on_time += 1
    mismatched = [r["decision_day"] for r in rows
                  if recomputed_state(r["decision_day"], candles) != r["state"]]
    share = on_time / len(rows) if rows else 0.0
    return {
        "rows": len(rows), "on_time": on_time, "on_time_share": share,
        "state_mismatches": len(mismatched),
        "mismatched_days": [d.isoformat() for d in mismatched[:10]],
        "passed": bool(len(rows) >= MIN_ROWS and share >= MIN_ON_TIME_SHARE
                       and len(mismatched) <= MAX_STATE_MISMATCHES),
    }


def accounts(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    prices = [r["exec_price"] for r in rows]
    out = {}
    for name, w in engine.account_weights(rows).items():
        e = engine.curve(prices, w)
        out[name] = {"total_return": float(e[-1] - 1.0),
                     "max_drawdown": engine.drawdown(e)}
    return out


def risk(rows: list[dict[str, Any]], acc: dict[str, dict[str, float]]) -> dict[str, Any]:
    """P2."""
    paper, hold = acc["paper"]["max_drawdown"], acc["hold"]["max_drawdown"]
    killed = any(r["stopped"] for r in rows) or paper > engine.KILL_DRAWDOWN
    ratio_asked = hold >= HOLD_DRAWDOWN_FLOOR
    ratio_ok = (paper <= DRAWDOWN_RATIO * hold) if ratio_asked else True
    return {"killed": bool(killed), "ratio_asked": bool(ratio_asked),
            "paper_drawdown": paper, "hold_drawdown": hold,
            "passed": bool(not killed and ratio_ok)}


def result(acc: dict[str, dict[str, float]]) -> dict[str, Any]:
    """P3."""
    paper, hold = acc["paper"]["total_return"], acc["hold"]["total_return"]
    passed = paper > 0 if hold > 0 else paper > hold
    return {"paper_total": paper, "hold_total": hold, "passed": bool(passed)}


def execution(rows: list[dict[str, Any]], candles: pd.DataFrame) -> dict[str, Any]:
    """P4: the same decisions booked at the open of the day they applied to."""
    opens = []
    for r in rows:
        nxt = r["decision_day"] + timedelta(days=1)
        if nxt not in candles.index:
            return {"passed": False, "missing_open": nxt.isoformat()}
        opens.append(float(candles.loc[nxt, "open"]))
    weights = [r["weight"] for r in rows]
    recorded = float(engine.curve([r["exec_price"] for r in rows], weights)[-1] - 1.0)
    at_open = float(engine.curve(opens, weights)[-1] - 1.0)
    gap = abs(recorded - at_open)
    return {"recorded_total": recorded, "at_open_total": at_open, "gap": gap,
            "passed": bool(gap <= MAX_EXECUTION_GAP)}


def verdict(p1: bool, p2: bool, p3: bool, p4: bool) -> str:
    """§7: a failed rule is a failure; a record that cannot be trusted is void."""
    if not (p2 and p3):
        return PT_FAIL
    if not (p1 and p4):
        return PT_INVALID
    return PT_PASS


def ledger_agrees(rows: list[dict[str, Any]]) -> float | None:
    """Largest gap between the recorded equity and the recomputed one."""
    recorded = [r["equity"] for r in rows]
    if not rows or any(e is None for e in recorded):
        return None
    again = engine.curve([r["exec_price"] for r in rows], [r["weight"] for r in rows])
    return float(np.max(np.abs(again - np.asarray(recorded))))


def evaluate(rows: list[dict[str, Any]], candles: pd.DataFrame) -> dict[str, Any]:
    period = engine.in_period(rows)
    if not period:
        return {"verdict": NOT_FINISHED, "rows": 0}
    acc = accounts(period)
    out: dict[str, Any] = {
        "rows": len(period),
        "first_day": period[0]["decision_day"].isoformat(),
        "last_day": period[-1]["decision_day"].isoformat(),
        "accounts": acc, "equity_gap": ledger_agrees(period),
        "venues": sorted({r["venue"] or "unknown" for r in period}),
        "changes": int(np.count_nonzero(
            np.diff([r["weight"] for r in period], prepend=0.0))),
    }
    killed = any(r["stopped"] for r in period)
    if not period_is_over(period, candles) and not killed:
        out["verdict"] = NOT_FINISHED
        return out
    p1, p2 = integrity(period, candles), risk(period, acc)
    p3, p4 = result(acc), execution(period, candles)
    out.update({"P1": p1, "P2": p2, "P3": p3, "P4": p4,
                "verdict": verdict(p1["passed"], p2["passed"],
                                   p3["passed"], p4["passed"])})
    return out


# --- running -----------------------------------------------------------------

def run(directory: str) -> dict[str, Any]:
    files = verified_files(directory)
    rows = ledger(read_table(directory, files, "paper_decisions"))
    name, venue = _pick(files, "klines_", SYMBOL, "_1d")
    if name is None:
        raise InputError(f"no daily candles for {SYMBOL} in {directory}")
    candles = daily_candles(read_table(directory, files, name[:-len(".csv.gz")]))
    out = evaluate(rows, candles)
    out.update({"candle_file": name, "candle_venue": venue,
                "generated_at": datetime.now(timezone.utc).isoformat()})
    return out


def _pct(x: float) -> str:
    return f"{x * 100:+.1f}%"


def _mark(flag: bool) -> str:
    return "да" if flag else "**нет**"


def format_report(res: dict[str, Any], notes: str = "") -> str:
    lines = ["# PT-1 — бумажное ведение: результат", "",
             f"Спецификация: `{SPEC_PATH}`. Свечи: `{res.get('candle_file')}` "
             f"({res.get('candle_venue') or 'площадка не указана'}).", ""]
    if not res.get("rows"):
        lines.append("В выгрузке нет ни одной строки бумажного журнала.")
        return "\n".join(lines) + "\n"
    lines += [f"Период: {res['first_day']} → {res['last_day']}, строк: {res['rows']}, "
              f"изменений доли: {res['changes']}, площадки цен: "
              f"{', '.join(res['venues'])}.", ""]
    if res["verdict"] == NOT_FINISHED:
        lines += ["**180 дней ещё не прошли — вердикта нет.** Цифры ниже — "
                  "описание, решений по ним не принимается.", ""]
    else:
        lines += [f"## Вердикт: `{res['verdict']}`", ""]
    labels = {"paper": "бумажный портфель", "hold": "держать BTC",
              "h3": "тренд без расчёта доли", "h3_fraction": "тренд в доле 0.71"}
    lines += ["| Счёт | Итог | Макс. просадка |", "|---|---|---|"]
    for name, label in labels.items():
        a = res["accounts"][name]
        lines.append(f"| {label} | {_pct(a['total_return'])} | "
                     f"{a['max_drawdown'] * 100:.1f}% |")
    lines.append("")
    if res.get("equity_gap") is not None:
        lines += [f"Записанный ботом счёт отличается от пересчитанного не больше "
                  f"чем на {res['equity_gap']:.2e}.", ""]
    if "P1" in res:
        p1, p2, p3, p4 = res["P1"], res["P2"], res["P3"], res["P4"]
        lines += ["| | Критерий | Значение | Выполнен |", "|---|---|---|---|",
                  f"| P1 | журнал цел | строк {p1['rows']} (нужно ≥ {MIN_ROWS}); "
                  f"вовремя {p1['on_time_share'] * 100:.1f}%; расхождений состояния "
                  f"{p1['state_mismatches']} | {_mark(p1['passed'])} |",
                  f"| P2 | риск | выключение: {'сработало' if p2['killed'] else 'нет'}; "
                  f"просадка {p2['paper_drawdown'] * 100:.1f}% против "
                  f"{p2['hold_drawdown'] * 100:.1f}% у «держать» | {_mark(p2['passed'])} |",
                  f"| P3 | результат | {_pct(p3['paper_total'])} против "
                  f"{_pct(p3['hold_total'])} у «держать» | {_mark(p3['passed'])} |"]
        if "gap" in p4:
            lines.append(f"| P4 | исполнение | по ценам учёта {_pct(p4['recorded_total'])}, "
                         f"по открытиям {_pct(p4['at_open_total'])}, разница "
                         f"{p4['gap'] * 100:.2f} п.п. | {_mark(p4['passed'])} |")
        else:
            lines.append(f"| P4 | исполнение | нет свечи {p4['missing_open']} | "
                         f"{_mark(False)} |")
        lines.append("")
        if p1["mismatched_days"]:
            lines += ["Дни с расхождением состояния: "
                      + ", ".join(p1["mismatched_days"]) + ".", ""]
    lines += ["180 дней — один рыночный режим. `PT_PASS` означает, что живое "
              "поведение правила не противоречит расчёту; доходность он не "
              "доказывает.", ""]
    if notes.strip():
        lines += [notes.strip(), ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--json")
    args = parser.parse_args(argv)
    try:
        res = run(args.dir)
    except InputError as exc:
        print(f"input error: {exc}", file=sys.stderr)
        return 2
    notes = ""
    if os.path.exists(NOTES_PATH):
        with open(NOTES_PATH, encoding="utf-8") as fh:
            notes = fh.read()
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(format_report(res, notes))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=2, default=str)
    print(res["verdict"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
