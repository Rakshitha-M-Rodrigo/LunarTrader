"""Backtest TrendlineBreak4H on IBKR 1h continuous-future history (e.g. MNG).

Use for symbols without Databento data on disk. Requires IB Gateway running.
Read-only: requests historical data, places no orders.

Usage:
    python scripts/backtest_ibkr_swing.py --symbol MNG --duration "2 Y"
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bot.config.loader import load_config  # noqa: E402
from bot.execution.ibkr_broker import IBKRBroker  # noqa: E402
from bot.research.data import _decorate, resample  # noqa: E402
from bot.research.metrics import summarize  # noqa: E402
from bot.research.sim import ExitCfg, run_signals  # noqa: E402
from bot.research.specs import SPECS  # noqa: E402
from bot.research.strategies import prepare, trendline_signals  # noqa: E402

H = pd.Timedelta(hours=1)


def frames_from_1h(b1h: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Research-format 4H and D frames from a UTC-indexed 1h OHLCV frame."""
    df = b1h[["open", "high", "low", "close", "volume"]].astype(float).copy()
    df["start"] = pd.DatetimeIndex(df.index).tz_convert("UTC")
    df = _decorate(df.reset_index(drop=True), H)
    return {"4H": resample(df, "4H", base=H), "D": resample(df, "D", base=H)}


def evaluate(fr: dict, sym: str, seeds: int = 50) -> dict:
    spec = SPECS[sym]
    prep = prepare(fr, "4H", spec, 5)
    side, stop = trendline_signals(prep, "break_cont", "D")
    cfg = ExitCfg(target_r=10.0, trail_atr=3.0)
    tr = run_signals(prep.arrs, side, stop, spec, cfg)
    warm = np.zeros(len(prep.df), bool)
    warm[min(420, len(warm)):] = True      # skip the indicator warm-up period
    out = summarize(tr, prep.df, spec, warm)
    c = prep.arrs["close"]
    nulls = []
    for sd in range(seeds):
        flip = np.random.default_rng(sd).choice([-1, 1], len(side))
        rs = (side != 0) * flip
        rst = c - rs * np.abs(c - stop)
        nulls.append(summarize(run_signals(prep.arrs, rs, rst, spec, cfg), prep.df, spec, warm)["net_usd"])
    out["null_p"] = float(np.mean(np.array(nulls) >= out["net_usd"]))
    return out


async def main_async(sym: str, duration: str) -> None:
    cfg = load_config()
    b = IBKRBroker(cfg.ibkr_host, cfg.ibkr_port, cfg.ibkr_client_id + 20)
    await b.connect()
    try:
        b1h = await b.history_1h(sym, duration)
    finally:
        await b.disconnect()
    print(f"{sym}: {len(b1h)} 1h bars {b1h.index.min()} → {b1h.index.max()}")
    out = evaluate(frames_from_1h(b1h), sym)
    print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in out.items()})
    print("Promote to swing_main VALIDATED_SYMBOLS only if PF > 1.3, trades >= 30, null_p < 0.2.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="MNG")
    ap.add_argument("--duration", default="2 Y")
    a = ap.parse_args()
    asyncio.run(main_async(a.symbol, a.duration))


if __name__ == "__main__":
    main()
