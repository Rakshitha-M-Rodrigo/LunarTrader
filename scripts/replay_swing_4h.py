"""Replay the live swing path (Swing4HController + TrendlineBreak4H) on Databento data.

A simulated broker fills market entries at the next 1h bar open (+1 tick),
holds the bracket stop/target, applies stop moves, and fills stops/targets on
1h bars (stop first). Output is compared with the research backtest trades.

Usage:
    python scripts/replay_swing_4h.py --symbol MGC --start 2025-01-01
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import bot.risk.engine as risk_mod  # noqa: E402
from bot.execution.ibkr_broker import Fill  # noqa: E402
from bot.portfolio.tracker import PortfolioTracker  # noqa: E402
from bot.research.data import load_5m, load_frames, split_mask  # noqa: E402
from bot.research.metrics import summarize  # noqa: E402
from bot.research.sim import ExitCfg, run_signals  # noqa: E402
from bot.research.specs import SPECS  # noqa: E402
from bot.research.strategies import prepare, trendline_signals  # noqa: E402
from bot.risk.engine import RiskEngine  # noqa: E402
from bot.execution.contracts import STOCKS as STOCK_SYMS  # noqa: E402
from bot.runners.swing_4h import Swing4HController, market_open, stock_market_open  # noqa: E402
from bot.strategies.base import Side  # noqa: E402
from bot.strategies.trendline_break_4h import TrendlineBreak4H  # noqa: E402


class SimBroker:
    def __init__(self, b1h: pd.DataFrame, tick: float):
        self.b = b1h
        self.tick = tick
        self.now = None
        self.pos = 0
        self.stop = self.target = None
        self.pending = None      # (side, contracts, stop, target)
        self.last_fill = None
        self.cursor = 0          # index of next 1h bar to process
        self.trades = []
        self.sig_b = None        # optional signal-chart bars (cross-contract mode)

    def advance(self, now):
        """Process 1h bars with start + 1h <= now."""
        starts = self.b.index
        while self.cursor < len(starts) and starts[self.cursor] + pd.Timedelta(hours=1) <= now:
            o, h, l, c = self.b.iloc[self.cursor][["open", "high", "low", "close"]]
            if self.pending is not None:
                side, n, st, tg = self.pending
                px = o + side * self.tick
                self.pos, self.stop, self.target, self.pending = side * n, st, tg, None
                self.entry = px
                self.entry_time = starts[self.cursor]
            if self.pos:
                side = 1 if self.pos > 0 else -1
                hit_stop = l <= self.stop if side > 0 else h >= self.stop
                hit_tgt = h >= self.target if side > 0 else l <= self.target
                if hit_stop:
                    px = (min(self.stop, o) if side > 0 else max(self.stop, o)) - side * self.tick
                elif hit_tgt:
                    px = self.target
                if hit_stop or hit_tgt:
                    self.trades.append((self.entry_time, side, self.entry, px,
                                        "stop" if hit_stop else "target"))
                    self.pos, self.last_fill = 0, px
            self.cursor += 1
        self.now = now

    async def history_1h(self, symbol, duration):
        b = self.sig_b if self.sig_b is not None else self.b
        return b[(b.index + pd.Timedelta(hours=1) <= self.now)
                 & (b.index >= self.now - pd.Timedelta(days=365))]

    async def cross_basis(self, symbol, signal_symbol, held=False):
        """Traded close minus signal-chart close at the last completed common hour."""
        done = lambda b: b[b.index + pd.Timedelta(hours=1) <= self.now]["close"]
        j = done(self.b).index.intersection(done(self.sig_b).index)
        return float(self.b.loc[j[-1], "close"] - self.sig_b.loc[j[-1], "close"]) if len(j) else None

    async def position_qty(self, symbol):
        return self.pos

    async def account_equity(self):
        return 1e7

    async def available_margin(self):
        return 1e7

    async def open_positions(self):
        return []

    async def place_bracket(self, order, entry_type="limit"):
        side = 1 if order.side == Side.LONG else -1
        self.pending = (side, order.contracts, order.stop_loss, order.take_profit)
        # report the fill at the next bar open (what the broker would confirm)
        nxt = self.b[self.b.index + pd.Timedelta(hours=1) > self.now].iloc[0]
        px = nxt["open"] + side * self.tick
        return [Fill(0, order.symbol, "BUY" if side > 0 else "SELL", order.contracts, px, 0.0)]

    async def modify_stop(self, symbol, px):
        self.stop = px
        return True

    async def last_fill_price(self, symbol):
        return self.last_fill


class Quiet:
    async def on_fill(self, *a, **k): pass
    async def on_close(self, *a, **k): pass
    async def on_error(self, msg): print("ALERT:", msg)


def hourly(data, sym):
    if sym in STOCK_SYMS:
        from scripts.research_universe import load_1h
        return load_1h(sym)
    s = load_5m(data, sym).set_index("start")
    return s.groupby(s.index.floor("1h")).agg(open=("open", "first"), high=("high", "max"),
                                              low=("low", "min"), close=("close", "last"),
                                              volume=("volume", "sum"))


async def replay(sym, start, data, signal_symbol=None):
    spec = SPECS[sym]
    b1h = hourly(data, sym)
    tmp = Path(tempfile.mkdtemp())
    risk_mod._STATE_FILE = tmp / "risk.json"
    broker = SimBroker(b1h, spec.tick)
    if signal_symbol:
        broker.sig_b = hourly(data, signal_symbol)
    strat = TrendlineBreak4H(sym, {"tick_size": spec.tick})
    ctl = Swing4HController(strat, RiskEngine(max_contracts_per_symbol=1), broker, Quiet(),
                            PortfolioTracker(), tmp / "state.json", signal_symbol=signal_symbol)
    if sym in STOCK_SYMS:
        from scripts.backtest_ibkr_swing import frames_from_1h
        fr = frames_from_1h(b1h)
    else:
        fr = load_frames(data, signal_symbol or sym, ("4H", "D"))
    ends = fr["4H"]["end"]
    ends = ends[ends >= pd.Timestamp(start, tz="UTC")]
    for e in ends:
        now = e + pd.Timedelta(minutes=2)
        is_open = stock_market_open if sym in STOCK_SYMS else market_open
        while not is_open(now):                # same rule as the live runner
            now += pd.Timedelta(hours=1)
        broker.advance(now)
        await ctl.tick(now)
    broker.advance(ends.iloc[-1] + pd.Timedelta(days=30))
    return broker.trades, fr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="MGC")
    ap.add_argument("--start", default="2025-01-01")
    ap.add_argument("--data", default="~/Downloads/databento")
    ap.add_argument("--signal-symbol", default=None, help="chart to trade from (e.g. MGC for 1OZ)")
    a = ap.parse_args()
    spec = SPECS[a.symbol]
    trades, fr = asyncio.run(replay(a.symbol, a.start, a.data, a.signal_symbol))
    fees = 2 * spec.fee_side
    live_usd = [(t[1] * (t[3] - t[2])) * spec.point_value - fees for t in trades]
    print(f"LIVE PATH  trades={len(trades)} net=${sum(live_usd):,.0f} "
          f"win={np.mean([x > 0 for x in live_usd]):.2f}")

    prep = prepare(fr, "4H", spec, 5)
    P = TrendlineBreak4H(a.symbol).params      # backtest uses the live defaults
    side, stop = trendline_signals(prep, "break_cont", "D", buf_atr=P["buf_atr"],
                                   skip_sessions=tuple(P["skip_sessions"]),
                                   session_vol_gate=P["session_vol_gate"])
    rt = run_signals(prep.arrs, side, stop, spec, ExitCfg(target_r=P["target_r"], trail_atr=P["trail_atr"]))
    m = summarize(rt, prep.df, spec, split_mask(prep.df, a.start))
    print(f"BACKTEST   trades={m['trades']} net=${m['net_usd']:,.0f} win={m['win']:.2f}")
    r_entries = [prep.df["start"].iloc[t.entry_idx] for t in rt if split_mask(prep.df, a.start)[t.entry_idx]]
    l_entries = [t[0] for t in trades]
    common = len(set(r_entries) & set(l_entries))
    print(f"entries matched by timestamp: {common}/{len(r_entries)} backtest, {len(l_entries)} live")


if __name__ == "__main__":
    main()
