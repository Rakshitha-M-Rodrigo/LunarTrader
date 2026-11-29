"""FX and crypto strategy research on Databento 1h CME futures (micro-contract costs).

Families (well-known, few parameters):
  donchian   daily close beyond the prior N-day high/low, ATR chandelier trail
  rsi2       Connors-style: daily trend filter (close vs SMA200), enter on 4H RSI(2)
             extreme against it, exit on RSI recovery / time stop, ATR stop
  bollinger  4H close outside 2-sd band in the direction of mean reversion, exit at mid
  london     FX: range of 19:00-02:00 ET (Asian session); stop-entry on a break between
             02:00 and 08:00 ET, stop at the opposite side, exit 11:00 ET or 2R

Selection: each family's parameter grid is scored on 2022-24 (IS) by the pooled sum of R
across the group's markets; only the best IS setting per family is reported on 2025-26.
Random p: share of 100 random-direction runs with pooled OOS R >= the strategy's.

Usage:
    python scripts/research_fx_crypto.py
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bot.research.data import _decorate, resample  # noqa: E402
from bot.research.indicators import atr  # noqa: E402
from bot.research.sim import ExitCfg, _close_trade, manage, run_signals  # noqa: E402
from bot.research.specs import SPECS  # noqa: E402
from scripts.research_universe import load_1h  # noqa: E402

H = pd.Timedelta(hours=1)
SPLIT = pd.Timestamp("2025-01-01", tz="UTC")
GROUPS = {
    "FX": [("6E", "M6E"), ("6A", "M6A"), ("6B", "M6B"), ("6J", "MJY"), ("6C", "MCD"),
           ("6S", "6S"), ("6N", "6N"), ("6M", "6M"), ("6L", "6L")],
    "Crypto": [("BTC", "MBT"), ("ETH", "MET"), ("SOL", "MSL"), ("XRP", "XRP")],
}


def frames(chart: str) -> dict | None:
    b = load_1h(chart)
    if b is None or len(b) < 2000:
        return None
    df = b.astype(float).copy()
    df["start"] = pd.DatetimeIndex(df.index).tz_convert("UTC")
    h1 = _decorate(df.reset_index(drop=True), H)
    return {"1H": h1, "4H": resample(h1, "4H", base=H), "D": resample(h1, "D", base=H)}


def arrs_of(df: pd.DataFrame) -> dict:
    a = {k: df[k].to_numpy(float) for k in ("open", "high", "low", "close")}
    a["atr"] = atr(a["high"], a["low"], a["close"], 14)
    return a


def rsi(c: np.ndarray, n: int) -> np.ndarray:
    d = np.diff(c, prepend=c[0])
    up = pd.Series(np.clip(d, 0, None)).ewm(alpha=1 / n, adjust=False).mean()
    dn = pd.Series(np.clip(-d, 0, None)).ewm(alpha=1 / n, adjust=False).mean()
    return (100 - 100 / (1 + up / dn.replace(0, np.nan))).fillna(50).to_numpy()


def align_daily(df: pd.DataFrame, d: pd.DataFrame, col: str) -> np.ndarray:
    """Daily value known at each bar (previous completed day; no look-ahead)."""
    m = pd.merge_asof(df[["end"]].sort_values("end"), d[["end", col]].rename(columns={"end": "dend"}),
                      left_on="end", right_on="dend", direction="backward")
    return m[col].to_numpy()


# ── signal families: return (tf, side, stop, ExitCfg, exit_fn | None) ──────────────

def donchian(fr, n, trail):
    d = fr["D"]; a = arrs_of(d)
    hi = pd.Series(a["high"]).rolling(n).max().shift(1).to_numpy()
    lo = pd.Series(a["low"]).rolling(n).min().shift(1).to_numpy()
    c = a["close"]
    side = np.where(c > hi, 1, np.where(c < lo, -1, 0)).astype(np.int8)
    stop = c - side * 2.0 * a["atr"]
    return "D", d, a, side, stop, ExitCfg(target_r=None, trail_atr=trail)


def rsi2(fr, lo_th, hold):
    h4 = fr["4H"]; a = arrs_of(h4); d = fr["D"].copy()
    d["sma200"] = d["close"].rolling(200).mean()
    d["trend"] = np.sign(d["close"] - d["sma200"])
    tr = align_daily(h4, d, "trend")
    r = rsi(a["close"], 2)
    side = np.where((tr > 0) & (r < lo_th), 1, np.where((tr < 0) & (r > 100 - lo_th), -1, 0)).astype(np.int8)
    stop = a["close"] - side * 2.5 * a["atr"]
    return "4H", h4, a, side, stop, ExitCfg(target_r=1.0, trail_atr=None, max_bars=hold)


def bollinger(fr, n, k):
    h4 = fr["4H"]; a = arrs_of(h4); c = a["close"]
    m = pd.Series(c).rolling(n).mean().to_numpy(); sd = pd.Series(c).rolling(n).std().to_numpy()
    side = np.where(c < m - k * sd, 1, np.where(c > m + k * sd, -1, 0)).astype(np.int8)
    stop = c - side * 2.0 * a["atr"]
    # target = distance back to the mean, expressed as R of the 2-ATR stop
    return "4H", h4, a, side, stop, ExitCfg(target_r=1.0, trail_atr=None, max_bars=n)


def london(fr, rr, end_hour):
    """Stop-entry breakout of the Asian range during London morning (ET)."""
    h = fr["1H"]; et = h["et"]; hr = et.dt.hour.to_numpy()
    day = (et - pd.Timedelta(hours=19)).dt.normalize()   # Asian session 19:00 -> next day
    asia = (hr >= 19) | (hr < 2)
    g = pd.DataFrame({"day": day, "h": h["high"], "l": h["low"], "asia": asia})
    rng = g[g.asia].groupby("day").agg(hi=("h", "max"), lo=("l", "min"))
    return "1H", h, rng, rr, end_hour


def run_london(h, rng, rr, end_hour, spec, null_rng=None):
    o, hi_, lo_, c = (h[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    et = h["et"]; hr = et.dt.hour.to_numpy()
    day = (et - pd.Timedelta(hours=19)).dt.normalize().to_numpy()
    slip = spec.slip_ticks * spec.tick
    trades, done = [], set()
    rmap = rng.to_dict("index")
    for i in range(len(h)):
        if not (2 <= hr[i] < 8) or day[i] in done or day[i] not in rmap:
            continue
        R = rmap[day[i]]; top, bot = R["hi"], R["lo"]
        if not (top > bot):
            continue
        up, dn = hi_[i] > top, lo_[i] < bot
        if up == dn:
            continue
        s = 1 if up else -1
        if null_rng is not None and null_rng.random() < 0.5:
            s = -s
        done.add(day[i])
        entry = (max(top, o[i]) if s > 0 else min(bot, o[i])) + s * slip
        stop = bot if s > 0 else top
        risk = s * (entry - stop)
        if risk <= spec.tick:
            continue
        target = entry + s * rr * risk
        flat = np.zeros(len(h), bool)
        j_end = i
        while j_end < len(h) - 1 and day[j_end] == day[i] and hr[j_end] < end_hour:
            j_end += 1
        flat[j_end] = True
        j, px, why = manage(o, hi_, lo_, c, np.full(len(h), np.nan), i, s, entry, stop, target,
                            ExitCfg(target_r=rr), flat, slip, first_bar_target=False)
        trades.append((h["start"].iloc[i], _close_trade(i, j, s, entry, px, risk, spec, why)))
    return trades


def evaluate_family(fam: str, params: tuple, pairs, data, seeds: int = 0):
    out = []
    for chart, trade in pairs:
        if chart not in data:
            continue
        fr, spec = data[chart], SPECS[trade]
        if fam == "london":
            _, h, rng, rr, eh = london(fr, *params)
            tl = run_london(h, rng, rr, eh, spec)
            nulls = [run_london(h, rng, rr, eh, spec, np.random.default_rng(sd)) for sd in range(seeds)]
        else:
            tf, df, a, side, stop, cfg = {"donchian": donchian, "rsi2": rsi2, "bollinger": bollinger}[fam](fr, *params)
            side[:250 if tf == "D" else 300] = 0
            st = df["start"]
            tl = [(st.iloc[t.entry_idx], t) for t in run_signals(a, side, stop, spec, cfg)]
            nulls = []
            for sd in range(seeds):
                rs = (side != 0) * np.random.default_rng(sd).choice([-1, 1], len(side))
                nulls.append([(st.iloc[t.entry_idx], t) for t in run_signals(a, rs, a["close"] - rs * np.abs(a["close"] - stop), spec, cfg)])
        out.append((chart, trade, spec, tl, nulls))
    return out


def stats(tl, spec, oos: bool):
    sel = [t for ts, t in tl if (ts >= SPLIT) == oos]
    u = np.array([t.pnl_pts for t in sel]) * spec.point_value
    r = np.array([t.r for t in sel])
    pf = u[u > 0].sum() / -u[u < 0].sum() if (u < 0).any() else (np.inf if len(u) else np.nan)
    return dict(n=len(u), pf=pf, usd=u.sum(), R=r.sum() if len(r) else 0.0)


GRIDS = {
    "donchian": list(itertools.product((20, 55), (2.0, 3.0, 4.0))),
    "rsi2": list(itertools.product((5, 10), (3, 6))),
    "bollinger": list(itertools.product((20, 40), (2.0, 2.5))),
    "london": list(itertools.product((1.0, 2.0), (8, 11))),
}


def main() -> None:
    rows = []
    for group, pairs in GROUPS.items():
        data = {c: f for c, _ in pairs if (f := frames(c)) is not None}
        print(f"\n######## {group}: charts with data: {sorted(data)}")
        for fam, grid in GRIDS.items():
            if fam == "london" and group != "FX":
                continue
            scored = []
            for prm in grid:
                res = evaluate_family(fam, prm, pairs, data)
                is_R = sum(stats(tl, spec, False)["R"] for _, _, spec, tl, _ in res)
                scored.append((is_R, prm))
            is_R, best = max(scored)
            res = evaluate_family(fam, best, pairs, data, seeds=100)
            oos_R = sum(stats(tl, spec, True)["R"] for _, _, spec, tl, _ in res)
            null_R = [sum(stats(nl[sd], spec, True)["R"] for _, _, spec, _, nl in res) for sd in range(100)]
            p = float(np.mean(np.array(null_R) >= oos_R))
            print(f"\n{fam} best on 2022-24 = {best}  pooled R: IS {is_R:+.1f} | OOS {oos_R:+.1f}  random p={p:.2f}")
            for chart, trade, spec, tl, _ in res:
                a, b = stats(tl, spec, False), stats(tl, spec, True)
                print(f"   {chart:>3s}->{trade:<4s} IS n={a['n']:3d} PF={a['pf']:5.2f} | OOS n={b['n']:3d} PF={b['pf']:5.2f} ${b['usd']:>9,.0f}")
                rows.append(dict(group=group, family=fam, params=str(best), chart=chart, trade=trade,
                                 IS_n=a["n"], IS_pf=a["pf"], OOS_n=b["n"], OOS_pf=b["pf"], OOS_usd=b["usd"],
                                 pooled_p=p))
    pd.DataFrame(rows).to_csv("logs/research/fx_crypto.csv", index=False)
    print("\nsaved logs/research/fx_crypto.csv")


if __name__ == "__main__":
    main()
