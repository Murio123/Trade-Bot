"""Turn saved TradingView daily-bar responses into the canonical H3 input.

    python -I tools/tv_import.py --out data/import/tv \
        --fetched-at 2026-12-13T12:08:00+00:00 \
        BINANCE:BTCUSDT=/path/to/response.json ...

Standard library only and run with `-I`: the inputs are files received from
outside, and this script does nothing with them but parse JSON and copy
numbers. It computes nothing about the strategy.

Per symbol it writes `<EXCHANGE>_<TICKER>_1D.csv` (`t,o,h,l,c,v`, `t` in unix
seconds at 00:00 UTC), keeps the response as received under `raw/`, and
records both hashes in `manifest.json`. The bar still forming at fetch time
is dropped (`reports/h3/SPEC.md` §3).
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
from datetime import datetime, timezone

DAY_SECONDS = 86_400
COLUMNS = ("t", "o", "h", "l", "c", "v")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def day(ts):
    return datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%d")


def convert(symbol, raw_path, out_dir, fetched_at):
    with open(raw_path, encoding="utf-8") as fh:
        payload = json.load(fh)
    if not payload.get("success"):
        raise SystemExit(f"{symbol}: the response is not marked successful")
    if payload.get("symbol") != symbol:
        raise SystemExit(f"{symbol}: the response is for {payload.get('symbol')!r}")
    if payload.get("interval") != "1D":
        raise SystemExit(f"{symbol}: interval is {payload.get('interval')!r}, not 1D")
    if payload.get("has_more"):
        raise SystemExit(f"{symbol}: the response is one page of a longer history")
    bars = payload["bars"]
    lengths = {len(bars[k]) for k in COLUMNS}
    if len(lengths) != 1:
        raise SystemExit(f"{symbol}: columns differ in length: {sorted(lengths)}")

    rows = [tuple(bars[k][i] for k in COLUMNS) for i in range(lengths.pop())]
    closed = [r for r in rows if int(r[0]) + DAY_SECONDS <= fetched_at]
    dropped = len(rows) - len(closed)
    if dropped > 1:
        raise SystemExit(f"{symbol}: {dropped} bars end after the fetch time")

    stem = symbol.replace(":", "_") + "_1D"
    os.makedirs(os.path.join(out_dir, "raw"), exist_ok=True)
    raw_copy = os.path.join(out_dir, "raw", stem + ".json")
    shutil.copyfile(raw_path, raw_copy)
    name = stem + ".csv"
    with open(os.path.join(out_dir, name), "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(COLUMNS)
        for r in closed:
            writer.writerow([int(r[0]), *[repr(float(x)) for x in r[1:]]])
    return {
        "name": name, "sha256": sha256_file(os.path.join(out_dir, name)),
        "rows": len(closed), "first_day": day(closed[0][0]),
        "last_day": day(closed[-1][0]), "forming_bars_dropped": dropped,
        "raw": os.path.join("raw", stem + ".json"),
        "raw_sha256": sha256_file(raw_copy),
        "source": "TradingView mcp-tv-get-ohlcv, interval 1D, format columns",
        "description": payload.get("description"),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--fetched-at", required=True,
                        help="ISO time the responses were received")
    parser.add_argument("pairs", nargs="+", metavar="SYMBOL=PATH")
    args = parser.parse_args(argv)
    fetched = datetime.fromisoformat(args.fetched_at)
    if fetched.tzinfo is None:
        raise SystemExit("--fetched-at needs a UTC offset")
    files = {}
    for pair in args.pairs:
        symbol, _, path = pair.partition("=")
        files[symbol] = convert(symbol, path, args.out, int(fetched.timestamp()))
    manifest = {"fetched_at": fetched.astimezone(timezone.utc).isoformat(),
                "files": files}
    with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=1, sort_keys=True)
    for symbol, entry in files.items():
        print(f"{symbol}: {entry['rows']} rows {entry['first_day']} -> "
              f"{entry['last_day']} sha256 {entry['sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
