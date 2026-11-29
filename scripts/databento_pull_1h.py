"""Download 1-hour OHLCV from Databento with a hard spend cap, back-adjust futures rolls.

Futures: GLBX.MDP3 continuous `{ROOT}.v.0` (volume roll). A roll is where
instrument_id changes; all earlier bars are shifted by
(new contract first open - old contract last close) — additive (Panama)
adjustment, same method as the existing ~/Downloads/databento files.
Equities: XNAS.ITCH (Nasdaq-venue prints only: price is fine, volume is partial).

The API key is read from .env (DATABENTO_API_KEY) and never printed.

Usage:
    python scripts/databento_pull_1h.py --futures MNG NG --cap 1.0
    python scripts/databento_pull_1h.py --equities GLD SPY --cap 0.5
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

OUT = Path("~/Downloads/databento/hourly").expanduser()
START, END = "2021-11-28", "2026-11-28T10:00:00"


def _client():
    import databento as db
    with open(Path(__file__).resolve().parents[1] / ".env") as fh:
        key = next(l.split("=", 1)[1].strip().strip('"\'')
                   for l in fh if l.startswith("DATABENTO_API_KEY="))
    return db.Historical(key)


def _requests(futures, equities, start):
    reqs = [dict(dataset="GLBX.MDP3", symbols=[f"{s}.v.0"], stype_in="continuous",
                 schema="ohlcv-1h", start=start, end=END) for s in futures]
    if equities:
        reqs.append(dict(dataset="XNAS.ITCH", symbols=list(equities), schema="ohlcv-1h",
                         start=start, end=END))
    return reqs


def back_adjust(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Additive back-adjustment at instrument_id changes.

    Example:
        adj, rolls = back_adjust(raw_df)
    """
    df = df.sort_index().copy()
    iid = df["instrument_id"].to_numpy()
    adj = pd.Series(0.0, index=df.index)
    name = df["raw_symbol"] if "raw_symbol" in df else df["instrument_id"]
    rolls, cum = [], 0.0
    for i in range(len(df) - 1, 0, -1):
        if iid[i] != iid[i - 1]:
            gap = float(df["open"].iloc[i] - df["close"].iloc[i - 1])
            cum += gap
            adj.iloc[:i] = cum
            rolls.append({"roll_ts_utc": str(df.index[i]), "from": str(name.iloc[i - 1]),
                          "to": str(name.iloc[i]), "gap": gap})
    for k in ("open", "high", "low", "close"):
        df[k] = df[k] + adj
    df["adjust"] = adj
    return df, rolls[::-1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--futures", nargs="*", default=[])
    ap.add_argument("--equities", nargs="*", default=[])
    ap.add_argument("--cap", type=float, required=True, help="abort if quoted total exceeds this (USD)")
    ap.add_argument("--start", default=START)
    a = ap.parse_args()
    c = _client()
    OUT.mkdir(parents=True, exist_ok=True)
    raw_dir = OUT / "raw"
    raw_dir.mkdir(exist_ok=True)

    def raw_path(r):
        """Cache name includes the date range; legacy (range-less) files are migrated."""
        base = "_".join(r["symbols"]) + "_ohlcv-1h"
        rng = f"{r['start'][:10]}_{r['end'][:10]}"
        new = raw_dir / f"{base}_{rng}.dbn.zst"
        legacy = raw_dir / f"{base}.dbn.zst"
        if legacy.exists() and not new.exists() and (r["start"], r["end"]) == (START, END):
            legacy.rename(new)
        return new

    reqs = _requests(a.futures, a.equities, a.start)
    # Already-downloaded raw files are reused and cost nothing.
    quotes = [0.0 if raw_path(r).exists() else c.metadata.get_cost(**r) for r in reqs]
    total = sum(quotes)
    print(f"quoted total ${total:.4f} (cap ${a.cap:.2f})")
    if total > a.cap:
        raise SystemExit("over cap: nothing downloaded")
    ledger_p = OUT / "pull_ledger.json"
    ledger = json.loads(ledger_p.read_text()) if ledger_p.exists() else []
    for r, q in zip(reqs, quotes):
        import databento as db
        rp = raw_path(r)
        if not rp.exists():
            # Download to .part and rename only when complete, so an interrupted
            # stream is never mistaken for a finished (free, cached) file.
            part = rp.with_name(rp.name + ".part")
            c.timeseries.get_range(**r, path=str(part))
            part.rename(rp)
            if q:   # record spend as soon as the bytes are on disk
                ledger.append({"time": datetime.now(timezone.utc).isoformat(), "dataset": r["dataset"],
                               "symbols": r["symbols"], "schema": "ohlcv-1h", "start": r["start"],
                               "end": r["end"], "quoted_usd": round(q, 4)})
                ledger_p.write_text(json.dumps(ledger, indent=2))
        df = db.DBNStore.from_file(str(rp)).to_df()
        if r["dataset"] == "GLBX.MDP3":
            root = r["symbols"][0].split(".")[0]
            df, rolls = back_adjust(df)
            df.to_csv(OUT / f"{root}_ohlcv-1h_backadj.csv")
            pd.DataFrame(rolls).to_csv(OUT / f"{root}_rolls.csv", index=False)
            print(f"{root}: {len(df):,} bars, {len(rolls)} rolls, ${q:.4f}")
        else:
            for sym, g in df.groupby("symbol"):
                g.to_csv(OUT / f"{sym}_ohlcv-1h.csv")
                print(f"{sym}: {len(g):,} bars")
            print(f"equities ${q:.4f}")

    print(f"done; ledger {ledger_p}")


if __name__ == "__main__":
    main()
