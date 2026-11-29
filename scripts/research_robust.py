"""Robustness checks for the 4H trendline candidate selected on GC in-sample.

Checks: parameter neighbourhood, 2x/3x slippage, long vs short, per-year P&L,
1-bar entry delay, and a sign-randomised (coin-flip direction) null.

Usage:
    python scripts/research_robust.py --data ~/Downloads/databento --out logs/research
"""

from __future__ import annotations

import argparse
import dataclasses
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bot.research.data import load_frames, split_mask  # noqa: E402
from bot.research.metrics import summarize  # noqa: E402
from bot.research.sim import ExitCfg, run_signals  # noqa: E402
from bot.research.specs import SPECS  # noqa: E402
from bot.research.strategies import prepare, trendline_signals  # noqa: E402

SYMS = ["GC", "MGC", "1OZ", "CL", "ES", "MES", "NQ", "YM", "RTY"]


def run(prep, spec, family, bias, trail, buf, delay=0, rand_seed=None):
    side, stop = trendline_signals(prep, family, bias, buf_atr=buf)
    if rand_seed is not None:
        rng = np.random.default_rng(rand_seed)
        flip = rng.choice([-1, 1], size=len(side))
        c, a = prep.arrs["close"], prep.arrs["atr"]
        risk = np.abs(c - stop)
        side = (side != 0) * flip
        stop = c - side * risk
    if delay:
        side = np.concatenate([np.zeros(delay, side.dtype), side[:-delay]])
        stop = np.concatenate([np.full(delay, np.nan), stop[:-delay]])
    return run_signals(prep.arrs, side, stop, spec, ExitCfg(target_r=None, trail_atr=trail))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="~/Downloads/databento")
    ap.add_argument("--out", default="logs/research")
    args = ap.parse_args()
    rows = []
    for sym in SYMS:
        base = SPECS[sym]
        frames = load_frames(args.data, sym, ("4H", "D"))
        for left in (3, 5, 7):
            prep = prepare(frames, "4H", base, left)
            oos = split_mask(prep.df)
            segs = [("IS", ~oos), ("OOS", oos)]
            for family, bias, trail, buf, slip in itertools.product(
                    ["break_cont", "bounce"], ["D", "D+4H"], [2.0, 3.0, 4.0],
                    [0.3, 0.5, 0.8], [1, 3]):
                spec = dataclasses.replace(base, slip_ticks=slip)
                tr = run(prep, spec, family, bias, trail, buf)
                for seg, m in segs:
                    if m.sum():
                        rows.append({"symbol": sym, "test": "grid", "family": family, "left": left,
                                     "bias": bias, "trail": trail, "buf": buf, "slip": slip,
                                     "seg": seg, **summarize(tr, prep.df, spec, m)})
            if left == 5:
                for family in ("break_cont", "bounce"):
                    tr = run(prep, base, family, "D", 3.0, 0.5, delay=1)
                    for seg, m in segs:
                        if m.sum():
                            rows.append({"symbol": sym, "test": "delay1", "family": family, "left": 5,
                                         "bias": "D", "trail": 3.0, "buf": 0.5, "slip": 1, "seg": seg,
                                         **summarize(tr, prep.df, base, m)})
                    for seed in range(50):
                        tr = run(prep, base, family, "D", 3.0, 0.5, rand_seed=seed)
                        for seg, m in segs:
                            if m.sum():
                                rows.append({"symbol": sym, "test": "random_dir", "family": family,
                                             "left": 5, "bias": "D", "trail": 3.0, "buf": 0.5,
                                             "slip": 1, "seg": seg, "seed": seed,
                                             **summarize(tr, prep.df, base, m)})
                    tr = run(prep, base, family, "D", 3.0, 0.5)
                    t_year = pd.Series([t.pnl_pts * base.point_value for t in tr],
                                       index=prep.df["tdate"].dt.year.to_numpy()[[t.entry_idx for t in tr]])
                    for y, v in t_year.groupby(level=0).sum().items():
                        rows.append({"symbol": sym, "test": "year", "family": family, "left": 5,
                                     "bias": "D", "seg": str(y), "net_usd": v,
                                     "trades": int((t_year.index == y).sum())})
        print(sym, "done", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "robust.csv", index=False)
    print("wrote", out / "robust.csv")


if __name__ == "__main__":
    main()
