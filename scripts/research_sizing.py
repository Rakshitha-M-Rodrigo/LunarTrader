"""Position-sizing study: what to do when one contract risks more than the budget,
and the minimum account size per market.

Policies (fixed-fractional, one position per market, shared equity in portfolios):
  skip      size = floor(budget / risk_per_contract); 0 -> trade skipped (live behaviour)
  min1@X    as skip, but take 1 contract when its risk <= X of equity
  ladder    gold only: 1OZ and MGC are the same signal; use MGC when >=1 MGC fits, else 1OZ
  fitstop   tighten the stop so 1 contract fits the budget (changes the strategy itself)

Min account = smallest equity where 95% of historical trades size >= 1 at risk r.

Usage:
    python scripts/research_sizing.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bot.research.sim import ExitCfg, Trade, _close_trade, manage, run_signals  # noqa: E402
from bot.research.specs import SPECS  # noqa: E402
from bot.research.strategies import prepare, trendline_signals  # noqa: E402
from bot.strategies.trendline_break_4h import DEFAULTS as P  # noqa: E402
from scripts.research_universe import STOCKS, frames_from_1h, load_1h  # noqa: E402

OOS = pd.Timestamp("2025-01-01", tz="UTC")


def prep_signals(chart: str, trade: str):
    spec = SPECS[trade]
    prep = prepare(frames_from_1h(load_1h(chart)), "4H", spec, P["left"])
    side, stop = trendline_signals(prep, "break_cont", P["bias"], buf_atr=P["buf_atr"],
                                   max_ext_atr=P["max_ext_atr"], skip_sessions=tuple(P["skip_sessions"]),
                                   session_vol_gate=P["session_vol_gate"])
    side[:420] = 0
    return spec, prep, side, stop


def trade_list(chart: str, trade: str) -> list[dict]:
    spec, prep, side, stop = prep_signals(chart, trade)
    cfg = ExitCfg(target_r=P["target_r"], trail_atr=P["trail_atr"])
    st = prep.df["start"]
    return [dict(t0=st.iloc[t.entry_idx], t1=st.iloc[t.exit_idx], t=t, spec=spec, sym=trade,
                 stock=trade in STOCKS) for t in run_signals(prep.arrs, side, stop, spec, cfg)]


def fitstop_list(chart: str, trade: str, equity: float, rp: float) -> list[dict]:
    """Re-simulate with the initial stop pulled in so 1 contract risks <= rp * equity.

    Uses a fixed reference equity (no compounding) — it answers 'is a budget-fitted
    stop still a profitable strategy', not the account path.
    """
    spec, prep, side, stop = prep_signals(chart, trade)
    a = prep.arrs
    o, h, l, c, at = (a[k] for k in ("open", "high", "low", "close", "atr"))
    slip = spec.slip_ticks * spec.tick
    cfg = ExitCfg(target_r=P["target_r"], trail_atr=P["trail_atr"])
    max_pts = (equity * rp - 2 * spec.fee_side) / spec.point_value
    out, idx, k = [], np.flatnonzero(side != 0), 0
    while k < len(idx):
        t = idx[k]; k += 1; e = t + 1
        if e >= len(c):
            break
        s = int(side[t]); entry = o[e] + s * slip
        st_ = stop[t]
        if s * (entry - st_) > max_pts:
            st_ = entry - s * max_pts
        risk = s * (entry - st_)
        if not np.isfinite(risk) or risk <= spec.tick:
            continue
        j, px, why = manage(o, h, l, c, at, e, s, entry, st_, entry + s * cfg.target_r * risk, cfg, None, slip)
        tr = _close_trade(e, j, s, entry, px, risk, spec, why)
        out.append(dict(t0=prep.df["start"].iloc[e], t1=prep.df["start"].iloc[j], t=tr, spec=spec,
                        sym=trade, stock=False))
        while k < len(idx) and idx[k] < j:
            k += 1
    return out


def simulate(evs: list[dict], eq0: float, rp: float, policy: str = "skip", cap: float = 0.0,
             start: pd.Timestamp | None = None, ladder: dict | None = None,
             notional_cap: float = 1.0) -> dict:
    """Shared-equity event simulation. Sizes at entry, books at exit."""
    evs = [e for e in evs if start is None or e["t0"] >= start]
    tl = sorted([(e["t0"], 1, i) for i, e in enumerate(evs)] + [(e["t1"], 0, i) for i, e in enumerate(evs)],
                key=lambda x: (x[0], x[1]))
    eq = peak = eq0
    mdd, held, taken, skipped, forced = 0.0, {}, 0, 0, 0
    for _, kind, i in tl:
        e = evs[i]; t, spec = e["t"], e["spec"]
        if kind == 1:
            if e["stock"]:
                n = int(max(eq * rp - 2.0, 0) // max(t.risk, 1e-9))
                n = min(n, int(eq * notional_cap // max(t.entry, 1e-9)))
                use = spec
            else:
                use = spec
                if ladder and e["sym"] in ladder:
                    big = ladder[e["sym"]]
                    if (eq * rp) // (t.risk * big.point_value + 2 * big.fee_side) >= 1:
                        use = big
                per = t.risk * use.point_value + 2 * use.fee_side
                n = int((eq * rp) // per)
                if n == 0 and policy == "min1" and per <= cap * eq:
                    n, forced = 1, forced + 1
            if n > 0:
                held[i] = (n, use); taken += 1
            else:
                skipped += 1
        elif i in held:
            n, use = held.pop(i)
            gross = (t.pnl_pts + 2 * spec.fee_side / spec.point_value) * use.point_value * n
            fees = 2 * max(1.0, use.fee_side * n) if e["stock"] else 2 * use.fee_side * n
            eq += gross - fees
            peak = max(peak, eq); mdd = max(mdd, (peak - eq) / peak)
    return dict(end=eq, ret=eq / eq0 - 1, mdd=mdd, taken=taken, skipped=skipped, forced=forced)


def losing_streak(evs: list[dict]) -> int:
    best = cur = 0
    for e in sorted(evs, key=lambda x: x["t0"]):
        cur = cur + 1 if e["t"].pnl_pts < 0 else 0
        best = max(best, cur)
    return best


def main() -> None:
    eq0 = 2150.0
    oz, mgc, gld = trade_list("MGC", "1OZ"), trade_list("GC", "MGC"), trade_list("GLD", "GLD")
    print("=== A. 1OZ when one contract risks more than the budget (start US$2,150) ===")
    print(f"{'policy':34s} {'risk':>5s} | full 2022-26: {'end':>8s} {'ret':>6s} {'DD':>5s} {'taken':>5s} {'skip':>4s} {'forced':>6s} | 2025-26: {'ret':>6s} {'DD':>5s} {'skip':>4s}")
    for rp in (0.01, 0.02, 0.03):
        rows = [("skip (live today)", dict(policy="skip"))]
        rows += [(f"min 1 contract if risk <= {c:.0%}", dict(policy="min1", cap=c)) for c in (0.03, 0.05, 0.08)]
        rows += [("ladder 1OZ <-> MGC", dict(policy="skip", ladder={"1OZ": SPECS["MGC"]}))]
        for name, kw in rows:
            a = simulate(oz, eq0, rp, **kw); b = simulate(oz, eq0, rp, start=OOS, **kw)
            print(f"{name:34s} {rp:>5.0%} | {'':14s}${a['end']:>7,.0f} {a['ret']:>+6.0%} {a['mdd']:>5.0%} {a['taken']:>5d} {a['skipped']:>4d} {a['forced']:>6d} | {'':9s}{b['ret']:>+6.0%} {b['mdd']:>5.0%} {b['skipped']:>4d}")
        fs = fitstop_list("MGC", "1OZ", eq0, rp)
        a = simulate(fs, eq0, rp); b = simulate(fs, eq0, rp, start=OOS)
        u = np.array([e["t"].pnl_pts for e in fs]) * SPECS["1OZ"].point_value
        print(f"{'fit stop to budget':34s} {rp:>5.0%} | {'':14s}${a['end']:>7,.0f} {a['ret']:>+6.0%} {a['mdd']:>5.0%} {a['taken']:>5d} {a['skipped']:>4d} {'':>6s} | {'':9s}{b['ret']:>+6.0%} {b['mdd']:>5.0%} {b['skipped']:>4d}   (per-contract PF {u[u>0].sum()/-u[u<0].sum():.2f})")
        print()

    print("=== B. GLD: integer shares, notional cap (cash 1.0x vs margin 2.0x) ===")
    for nc in (1.0, 2.0):
        for rp in (0.01, 0.02):
            a = simulate(gld, eq0, rp, notional_cap=nc); b = simulate(gld, eq0, rp, start=OOS, notional_cap=nc)
            print(f"GLD notional<= {nc:.0f}x equity, risk {rp:.0%}: full {a['ret']:+.0%} DD {a['mdd']:.0%} | 2025-26 {b['ret']:+.0%} DD {b['mdd']:.0%}")

    print("\n=== C. Minimum account size (95% of trades size >= 1 unit) ===")
    print(f"{'market':10s} {'median risk':>11s} {'p95 risk':>9s} {'min @1%':>9s} {'min @2%':>9s} {'worst streak':>12s} {'DD @ min@1%':>11s}")
    from scripts.research_universe import UNIVERSE
    import csv
    res = {r["trade"]: r for r in csv.DictReader(open("logs/research/universe.csv"))}
    keep = [(c, t) for g, c, t in UNIVERSE if t in res and float(res[t]["IS_pf"] or 0) >= 1.25 and float(res[t]["OOS_pf"] or 0) >= 1.25]
    for chart, tr in keep + [("GC", "MGC")]:
        evs = trade_list(chart, tr)
        r = np.array([e["t"].risk * e["spec"].point_value + 2 * e["spec"].fee_side for e in evs])
        if evs[0]["stock"]:
            r = np.array([e["t"].risk + 2.0 for e in evs])
        p95 = np.percentile(r, 95)
        m1, m2 = p95 / 0.01, p95 / 0.02
        dd = simulate(evs, m1, 0.01, notional_cap=2.0)["mdd"]
        print(f"{chart+'->'+tr:10s} ${np.median(r):>10,.0f} ${p95:>8,.0f} ${m1:>8,.0f} ${m2:>8,.0f} {losing_streak(evs):>12d} {dd:>11.0%}")
    print("(stocks: risk per share; min account for 1 share — share count scales with equity)")


if __name__ == "__main__":
    main()
