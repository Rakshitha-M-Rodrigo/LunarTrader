"""Universe study: the live TrendlineBreak4H rules on many markets + a small-account simulation.

Signals come from the liquid chart (`chart`), trades are costed at the contract you
would actually trade (`trade`) — e.g. NG chart -> MNG trades, 6E chart -> M6E trades.
Rules are the live defaults (TrendlineBreak4H.DEFAULTS), nothing is fitted here.

Windows: IS = before 2025-01-01, OOS = 2025-01-01 onward. Random p = share of 100
random-direction runs (same entries/stops) with OOS net >= the strategy's OOS net.

Account simulation: start equity in USD, risk `risk_pct` of current equity per trade,
contracts = floor(budget / per-contract risk incl. fees); a trade that sizes to 0 is
skipped. Stocks size in shares with IBKR's $1/order minimum.

Usage:
    python scripts/research_universe.py --equity 2150 --risk-pct 0.02
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bot.research.data import load_5m, split_mask  # noqa: E402
from bot.research.sim import ExitCfg, run_signals  # noqa: E402
from bot.research.specs import SPECS  # noqa: E402
from bot.research.strategies import prepare, trendline_signals  # noqa: E402
from bot.strategies.trendline_break_4h import DEFAULTS  # noqa: E402
from scripts.backtest_ibkr_swing import frames_from_1h  # noqa: E402

D5 = "~/Downloads/databento"
HOURLY = Path("~/Downloads/databento/hourly").expanduser()
STOCKS = {"GLD", "IAU", "SLV", "QQQ", "SPY", "AAPL", "NVDA", "MSFT", "TSLA", "AMZN"}

# (group, chart, trade)
UNIVERSE = [
    ("Gold", "GC", "MGC"), ("Gold", "MGC", "1OZ"),
    ("Nat gas", "NG", "MNG"), ("Nat gas", "MNG", "MNG"),
    ("Crude", "CL", "MCL"), ("Silver", "SI", "SIL"), ("Copper", "HG", "MHG"),
    ("Platinum", "PL", "PL"),
    ("FX", "6E", "M6E"), ("FX", "6A", "M6A"), ("FX", "6B", "M6B"), ("FX", "6J", "MJY"),
    ("FX", "6C", "MCD"),
    ("Crypto", "BTC", "MBT"), ("Rates", "ZN", "ZN"), ("Rates", "ZB", "ZB"),
    ("Grains", "ZC", "ZC"), ("Grains", "ZS", "ZS"), ("Grains", "ZW", "ZW"),
    ("Equity index", "ES", "MES"), ("Equity index", "NQ", "MNQ"),
    ("Equity index", "RTY", "M2K"), ("Equity index", "YM", "MYM"),
    ("Equity index", "NKD", "MNK"),
    ("Grains", "ZC", "MZC"), ("Grains", "ZS", "MZS"), ("Grains", "ZW", "MZW"),
    ("Grains", "KE", "KE"), ("Grains", "ZO", "ZO"), ("Grains", "ZL", "MZL"), ("Grains", "ZM", "MZM"),
    ("Energy", "HO", "MHO"), ("Energy", "RB", "MRB"), ("Crude", "CL", "QM"), ("Nat gas", "NG", "QG"),
    ("Metals", "PA", "PA"), ("Livestock", "HE", "HE"), ("Livestock", "LE", "LE"), ("Livestock", "GF", "GF"),
    ("Rates", "ZT", "ZT"), ("Rates", "ZF", "ZF"), ("Rates", "SR3", "SR3"),
    ("FX", "6S", "6S"), ("FX", "6N", "6N"), ("FX", "6M", "6M"), ("FX", "6L", "6L"),
    ("Crypto", "ETH", "MET"), ("Crypto", "SOL", "MSL"), ("Crypto", "XRP", "XRP"),
] + [("Stock/ETF", t, t) for t in sorted(STOCKS)]


def load_1h(chart: str) -> pd.DataFrame | None:
    """UTC-indexed 1h OHLCV for a chart symbol, or None if not on disk."""
    for p in (HOURLY / f"{chart}_ohlcv-1h_backadj.csv", HOURLY / f"{chart}_ohlcv-1h.csv"):
        if p.exists():
            d = pd.read_csv(p, index_col=0)
            d.index = pd.to_datetime(d.index, utc=True)
            return d[["open", "high", "low", "close", "volume"]].sort_index()
    try:
        s = load_5m(D5, chart).set_index("start")
    except Exception:
        return None
    return s.groupby(s.index.floor("1h")).agg(open=("open", "first"), high=("high", "max"),
                                              low=("low", "min"), close=("close", "last"),
                                              volume=("volume", "sum"))


def evaluate(chart: str, trade: str, equity: float, risk_pct: float, seeds: int = 100) -> dict | None:
    b = load_1h(chart)
    if b is None or len(b) < 3000:
        return None
    spec = SPECS[trade]
    fr = frames_from_1h(b)
    p = DEFAULTS
    prep = prepare(fr, "4H", spec, p["left"])
    side, stop = trendline_signals(prep, "break_cont", p["bias"], buf_atr=p["buf_atr"],
                                   max_ext_atr=p["max_ext_atr"],
                                   skip_sessions=tuple(p["skip_sessions"]),
                                   session_vol_gate=p["session_vol_gate"])
    cfg = ExitCfg(target_r=p["target_r"], trail_atr=p["trail_atr"])
    warm = np.zeros(len(side), bool)
    warm[420:] = True
    oos = np.asarray(split_mask(prep.df, "2025-01-01"))
    trades = [t for t in run_signals(prep.arrs, side, stop, spec, cfg) if warm[t.entry_idx - 1]]
    out = {"chart": chart, "trade": trade, "from": str(prep.df["start"].iloc[420].date())}
    for w, m in (("IS", ~oos), ("OOS", oos)):
        sel = [t for t in trades if m[t.entry_idx]]
        u = np.array([t.pnl_pts for t in sel]) * spec.point_value
        out[f"{w}_n"] = len(u)
        out[f"{w}_pf"] = u[u > 0].sum() / -u[u < 0].sum() if (u < 0).any() else (np.inf if len(u) else np.nan)
        out[f"{w}_usd"] = u.sum()
    c = prep.arrs["close"]
    nulls = []
    for sd in range(seeds):
        rs = (side != 0) * np.random.default_rng(sd).choice([-1, 1], len(side))
        nt = run_signals(prep.arrs, rs, c - rs * np.abs(c - stop), spec, cfg)
        nulls.append(sum(t.pnl_pts for t in nt if warm[t.entry_idx - 1] and oos[t.entry_idx]) * spec.point_value)
    out["p"] = float(np.mean(np.array(nulls) >= out["OOS_usd"])) if out["OOS_n"] else np.nan
    risk_usd = np.array([t.risk * spec.point_value for t in trades])
    out["med_risk_usd"] = float(np.median(risk_usd)) if len(risk_usd) else np.nan
    out.update(account_sim(trades, spec, equity, risk_pct, trade in STOCKS))
    return out


def account_sim(trades, spec, equity0: float, risk_pct: float, stock: bool) -> dict:
    """Fixed-fractional sizing over the full history, one position at a time."""
    eq, peak, mdd, taken, skipped = equity0, equity0, 0.0, 0, 0
    fee_pts = 2 * spec.fee_side / spec.point_value
    for t in trades:
        gross_pts = t.pnl_pts + fee_pts                          # per unit, before fees
        per_unit = t.risk * spec.point_value + 2 * spec.fee_side
        n = int((eq * risk_pct) // per_unit) if per_unit > 0 else 0
        if stock and n > 0:
            n = int((eq * risk_pct - 2.0) // (t.risk * spec.point_value)) if t.risk > 0 else 0
            n = min(n, int(eq // max(t.entry, 1e-9)))            # cash account: no leverage
        if n <= 0:
            skipped += 1
            continue
        fees = 2 * max(1.0, spec.fee_side * n) if stock else 2 * spec.fee_side * n
        eq += gross_pts * spec.point_value * n - fees
        taken += 1
        peak = max(peak, eq)
        mdd = max(mdd, (peak - eq) / peak)
        if eq <= 0:
            break
    return {"acct_taken": taken, "acct_skipped": skipped, "acct_end": eq, "acct_mdd": mdd}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--equity", type=float, default=2150.0, help="start equity, USD")
    ap.add_argument("--risk-pct", type=float, default=0.02)
    ap.add_argument("--out", default="logs/research/universe.csv")
    a = ap.parse_args()
    rows = []
    for group, chart, trade in UNIVERSE:
        r = evaluate(chart, trade, a.equity, a.risk_pct)
        if r is None:
            print(f"skip {chart}->{trade}: no data")
            continue
        r["group"] = group
        rows.append(r)
        print(f"{group:12s} {chart:>4s}->{trade:<4s} IS n={r['IS_n']:3d} PF={r['IS_pf']:5.2f} | "
              f"OOS n={r['OOS_n']:3d} PF={r['OOS_pf']:5.2f} ${r['OOS_usd']:>10,.0f} p={r['p']:.2f} | "
              f"risk/ct ${r['med_risk_usd']:>8,.0f} | acct ${r['acct_end']:>9,.0f} "
              f"taken {r['acct_taken']} skipped {r['acct_skipped']} mdd {r['acct_mdd']:.0%}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
