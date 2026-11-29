"""Run the trendline / ORB / Donchian research grid on Databento CSVs.

Protocol (fixed before looking at results):
    IS  = trade dates before 2025-01-01 (GC, MGC, ES, MES have ~3.1 years)
    OOS = trade dates from 2025-01-01 (all 9 symbols, ~2 years)
    Configs are selected on IS only, per asset class:
        gold   -> selected on GC IS, judged OOS on GC, MGC, 1OZ
        index  -> selected on ES IS, judged OOS on ES, MES, NQ, YM, RTY
        CL has no IS data; it receives both selections as an extra OOS check.

Usage:
    python scripts/research_run.py --data ~/Downloads/databento --out logs/research
    python scripts/research_run.py --symbols GC ES --quick
"""

from __future__ import annotations

import argparse
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bot.research.data import load_frames, split_mask  # noqa: E402
from bot.research.metrics import summarize  # noqa: E402
from bot.research.sim import ExitCfg, run_signals  # noqa: E402
from bot.research.specs import SPECS  # noqa: E402
from bot.research.strategies import (  # noqa: E402
    donchian_signals, orb_trades, prepare, trendline_signals,
)

ALL = ["GC", "MGC", "1OZ", "ES", "MES", "NQ", "YM", "RTY", "CL"]
EXITS = {"T2": ExitCfg(target_r=2.0), "TR3": ExitCfg(target_r=None, trail_atr=3.0)}


def _rows(name: str, params: dict, trades, df, spec, sym) -> list[dict]:
    oos = split_mask(df)
    out = []
    for seg, m in (("IS", ~oos), ("OOS", oos)):
        if m.sum() == 0:
            continue
        s = summarize(trades, df, spec, m)
        out.append({"symbol": sym, "strategy": name, **params, "seg": seg, **s})
    return out


def run_symbol(data: str, sym: str, quick: bool) -> list[dict]:
    spec = SPECS[sym]
    frames = load_frames(data, sym)
    rows: list[dict] = []

    # buy & hold reference (1 contract, no costs)
    d = frames["D"]
    oos = split_mask(d)
    for seg, m in (("IS", ~oos), ("OOS", oos)):
        if m.sum():
            seg_d = d[m]
            rows.append({"symbol": sym, "strategy": "buy_hold", "seg": seg,
                         "net_usd": (seg_d["close"].iloc[-1] - seg_d["open"].iloc[0]) * spec.point_value,
                         "years": m.sum() / 252})

    tfs = ["15m", "4H"] if quick else ["5m", "15m", "4H", "D"]
    lefts = [5] if quick else [3, 5]
    for tf, left in itertools.product(tfs, lefts):
        prep = prepare(frames, tf, spec, left)
        for fam, bias, (ex_name, ex) in itertools.product(
                ["bounce", "break_cont", "break_rev"], ["none", "D", "D+4H"], EXITS.items()):
            if fam == "break_rev" and bias == "none":
                continue
            side, stop = trendline_signals(prep, fam, bias)
            tr = run_signals(prep.arrs, side, stop, spec, ex, prep.flat, prep.allow)
            rows += _rows("trendline", {"tf": tf, "family": fam, "left": left,
                                        "bias": bias, "exit": ex_name}, tr, prep.df, spec, sym)

    prep_d = prepare(frames, "D", spec, 5)
    for n in (20, 55):
        side, stop = donchian_signals(prep_d, n, 2.0)
        tr = run_signals(prep_d.arrs, side, stop, spec, EXITS["TR3"])
        rows += _rows("donchian", {"tf": "D", "family": f"dc{n}", "exit": "TR3"},
                      tr, prep_d.df, spec, sym)

    orb_grid = itertools.product([5, 15, 30], ["breakout", "first_candle"], ["none", "D"],
                                 ["range", "atr10"], [None, 2.0])
    if quick:
        orb_grid = [(15, "breakout", "D", "range", None), (5, "first_candle", "none", "atr10", 10.0)]
    else:
        orb_grid = list(orb_grid) + [(5, "first_candle", "none", "atr10", 10.0)]
    for orm, mode, bias, stop_mode, tgt in orb_grid:
        tr, df5 = orb_trades(frames, spec, orm, mode, bias, stop_mode, tgt)
        rows += _rows("orb", {"tf": "5m", "family": f"{mode}{orm}", "bias": bias,
                              "stop": stop_mode, "exit": f"T{tgt:g}" if tgt else "EOD"},
                      tr, df5, spec, sym)
    return rows


KEY = ["strategy", "tf", "family", "left", "bias", "exit", "stop"]


def select(res: pd.DataFrame, is_sym: str, min_trades: int = 30, top: int = 5) -> pd.DataFrame:
    """Top configs by IS Sharpe on `is_sym` (min trades, PF > 1)."""
    is_ = res[(res.symbol == is_sym) & (res.seg == "IS") & (res.strategy != "buy_hold")]
    is_ = is_[(is_.trades >= min_trades) & (is_.pf > 1.0)]
    return is_.sort_values("sharpe", ascending=False).head(top)[KEY + ["trades", "pf", "sharpe", "net_usd"]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="~/Downloads/databento")
    ap.add_argument("--out", default="logs/research")
    ap.add_argument("--symbols", nargs="*", default=ALL)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for sym in args.symbols:
        t = time.time()
        rows += run_symbol(args.data, sym, args.quick)
        print(f"{sym}: done in {time.time() - t:.1f}s", flush=True)
    res = pd.DataFrame(rows)
    for k in KEY:
        if k not in res:
            res[k] = np.nan
    res[KEY] = res[KEY].astype(object).where(res[KEY].notna(), "-")
    res.to_csv(out / "results.csv", index=False)
    print(f"wrote {out / 'results.csv'} ({len(res)} rows)")


if __name__ == "__main__":
    main()
