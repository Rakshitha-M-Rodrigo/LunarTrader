"""Multi-timeframe trendline, ORB and Donchian signal generators (research).

Trend direction
    Daily bias  : +1 if close > EMA50 and EMA50 rising over 5 days, -1 mirror, else 0.
    4H structure: +1 higher-high & higher-low swing pivots, -1 lower-high & lower-low.

Signal families on a chosen signal timeframe (5m / 15m / 4H / D):
    bounce      trend continuation: touch of an unbroken rising support line
                (long) / falling resistance line (short), rejection close.
    break_cont  trend continuation: first close through the pullback line
                (falling resistance in an uptrend -> long).
    break_rev   trend break: first close through the main line against the old
                trend, only when HTF bias is not opposed.
    orb         opening range breakout on 5m, optional daily-bias filter.
    donchian    daily N-day channel breakout baseline (Turtle-style entry).

Example:
    prep = prepare(frames, "15m", spec, left=5)
    side, stop = trendline_signals(prep, "bounce", bias_mode="D")
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from bot.research.data import align_htf
from bot.research.indicators import atr, ema, trendlines
from bot.research.specs import Spec

INTRADAY_TFS = {"5m", "15m"}
TF_MINUTES = {"5m": 5, "15m": 15, "4H": 240, "D": 1440}


def daily_bias(d: pd.DataFrame) -> np.ndarray:
    """Daily trend bias from EMA50 level and slope.

    Example:
        d["bias"] = daily_bias(d)
    """
    c = d["close"].to_numpy()
    e = ema(c, 50)
    slope = e - np.concatenate([np.full(5, np.nan), e[:-5]])
    b = np.zeros(len(c), np.int8)
    b[(c > e) & (slope > 0)] = 1
    b[(c < e) & (slope < 0)] = -1
    return b


@dataclass
class Prepared:
    df: pd.DataFrame
    arrs: dict[str, np.ndarray]
    tl: dict[str, np.ndarray]
    tf: str
    flat: np.ndarray | None
    allow: np.ndarray | None


def _tod_minutes(et: pd.Series) -> np.ndarray:
    return (et.dt.hour * 60 + et.dt.minute).to_numpy()


def _hm(s: str) -> int:
    hh, mm = s.split(":")
    return int(hh) * 60 + int(mm)


def prepare(frames: dict[str, pd.DataFrame], tf: str, spec: Spec,
            left: int = 5) -> Prepared:
    """Compute ATR, trendlines and aligned HTF trend on the signal timeframe.

    Args:
        frames: Output of data.load_frames.
        tf: Signal timeframe.
        spec: Contract spec (session times for intraday windows).
        left: Pivot strength (left = right bars).

    Example:
        prep = prepare(frames, "4H", SPECS["GC"], left=3)
    """
    d = frames["D"].copy()
    d["bias"] = daily_bias(d)
    h4 = frames["4H"].copy()
    tl4 = trendlines(h4["high"].to_numpy(), h4["low"].to_numpy(), h4["close"].to_numpy(), 3, 3)
    h4["struct"] = tl4["struct"]

    df = frames[tf].copy()
    df = align_htf(df, d, ["bias"], "d_")
    df = align_htf(df, h4, ["struct"], "h4_")
    df["d_bias"] = df["d_bias"].fillna(0)
    df["h4_struct"] = df["h4_struct"].fillna(0)

    h, l, c = (df[k].to_numpy() for k in ("high", "low", "close"))
    arrs = {k: df[k].to_numpy() for k in ("open", "high", "low", "close")}
    arrs["atr"] = atr(h, l, c, 14)
    tl = trendlines(h, l, c, left, left)

    flat = allow = None
    if tf in INTRADAY_TFS:
        tod = _tod_minutes(df["et"])
        per = TF_MINUTES[tf]
        o_, c_ = _hm(spec.rth_open), _hm(spec.rth_close)
        td = df["tdate"].to_numpy()
        day_change = np.concatenate([td[1:] != td[:-1], [True]])
        flat = (tod + per >= c_) | day_change
        allow = (tod >= o_) & (tod + per <= c_ - 30)
    return Prepared(df, arrs, tl, tf, flat, allow)


def _bias_ok(prep: Prepared, mode: str, strict: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Return (long_ok, short_ok) masks for the HTF filter mode."""
    db = prep.df["d_bias"].to_numpy()
    hs = prep.df["h4_struct"].to_numpy()
    n = len(db)
    if mode == "none":
        return np.ones(n, bool), np.ones(n, bool)
    if mode == "D":
        return (db > 0, db < 0) if strict else (db >= 0, db <= 0)
    if mode == "D+4H":
        if strict:
            return (db > 0) & (hs > 0), (db < 0) & (hs < 0)
        return (db >= 0) & (hs >= 0), (db <= 0) & (hs <= 0)
    if mode == "4H":
        return (hs > 0, hs < 0) if strict else (hs >= 0, hs <= 0)
    raise ValueError(mode)


def trendline_signals(prep: Prepared, family: str, bias_mode: str = "D",
                      touch_atr: float = 0.3, buf_atr: float = 0.5,
                      max_ext_atr: float = 1.0,
                      skip_sessions: tuple[tuple[int, int], ...] = (),
                      session_vol_gate: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Build per-bar side/stop arrays for a trendline family.

    Args:
        prep: Prepared frame.
        family: "bounce" | "break_cont" | "break_rev".
        bias_mode: "none" | "D" | "4H" | "D+4H".
        touch_atr: Bounce touch tolerance in ATR.
        buf_atr: Stop buffer beyond the line / swing in ATR.
        max_ext_atr: Breaks further than this from the line are skipped (chasing).
        skip_sessions: (start_hour, end_hour) ET windows; signal bars that START
            inside one are dropped. (22, 2) = the Asian overnight 4H bar, whose
            thin-volume breakouts lost money for gold in 2022-24 and 2025-26.
        session_vol_gate: Adaptive override for skip_sessions. A signal bar in a
            skipped session is KEPT when its volume is >= gate x the median volume
            of the same 4H bucket over the previous 60 sessions (real participation,
            e.g. an overnight news move). None = always skip. 2.0 chosen on 2022-24.

    Example:
        side, stop = trendline_signals(prep, "break_cont", "D+4H")
    """
    o, h, l, c, a = (prep.arrs[k] for k in ("open", "high", "low", "close", "atr"))
    tl = prep.tl
    sup, res = tl["sup"], tl["res"]
    n = len(c)
    side = np.zeros(n, np.int8)
    stop = np.full(n, np.nan)
    with np.errstate(invalid="ignore"):
        if family == "bounce":
            lok, sok = _bias_ok(prep, bias_mode)
            L = lok & ~tl["sup_brk"] & (l <= sup + touch_atr * a) & (c > sup) & (c > o)
            S = sok & ~tl["res_brk"] & (h >= res - touch_atr * a) & (c < res) & (c < o)
            side[L] = 1
            stop[L] = np.minimum(l, sup)[L] - buf_atr * a[L]
            side[S & ~L] = -1
            stop[S & ~L] = np.maximum(h, res)[S & ~L] + buf_atr * a[S & ~L]
        elif family in ("break_cont", "break_rev"):
            strict = family == "break_cont"
            lok, sok = _bias_ok(prep, bias_mode, strict=strict)
            up_break = ~tl["res_brk"] & (c > res) & (c - res <= max_ext_atr * a)
            dn_break = ~tl["sup_brk"] & (c < sup) & (sup - c <= max_ext_atr * a)
            L = lok & up_break
            S = sok & dn_break
            if family == "break_rev" and bias_mode == "none":
                pass  # identical to break_cont without a filter; kept for completeness
            long_stop = np.minimum(tl["last_pl"], c - 1.0 * a) - buf_atr * a
            short_stop = np.maximum(tl["last_ph"], c + 1.0 * a) + buf_atr * a
            side[L] = 1
            stop[L] = long_stop[L]
            side[S & ~L] = -1
            stop[S & ~L] = short_stop[S & ~L]
        else:
            raise ValueError(family)
    side[np.isnan(a)] = 0
    if skip_sessions:
        drop = in_sessions(prep.df["et"], skip_sessions)
        if session_vol_gate is not None and "volume" in prep.df:
            drop &= ~(bucket_rel_volume(prep.df) >= session_vol_gate)
        side[drop] = 0
    return side, stop


def bucket_rel_volume(df: pd.DataFrame, n: int = 60, min_periods: int = 20) -> np.ndarray:
    """Bar volume / median volume of the same 4H session bucket over the previous n sessions.

    Buckets are counted from the 18:00 ET open (0 = 18-22, 1 = 22-02, ...). Uses only
    past bars (shifted), NaN until `min_periods` prior bars of that bucket exist.

    Example:
        rv = bucket_rel_volume(prep.df)   # 2.0 = twice the usual volume for that session
    """
    b = df["et"].dt.hour.map(lambda h: (h - 18) % 24 // 4)
    v = df["volume"].astype(float)
    med = v.groupby(b).transform(lambda x: x.rolling(n, min_periods=min_periods).median().shift(1))
    return (v / med).to_numpy()


def in_sessions(et: pd.Series, sessions: tuple[tuple[int, int], ...]) -> np.ndarray:
    """True where the ET start hour falls in any [start, end) window (wraps midnight).

    Example:
        in_sessions(df["et"], ((22, 2),))   # 22:00-01:59 ET
    """
    hr = et.dt.hour.to_numpy()
    m = np.zeros(len(hr), bool)
    for a, b in sessions:
        m |= ((hr >= a) & (hr < b)) if a < b else ((hr >= a) | (hr < b))
    return m


def donchian_signals(prep: Prepared, n_entry: int = 20, stop_atr: float = 2.0
                     ) -> tuple[np.ndarray, np.ndarray]:
    """Daily channel breakout: close beyond prior N-bar high/low.

    Example:
        side, stop = donchian_signals(prep_d, 55, 2.0)
    """
    h = pd.Series(prep.arrs["high"])
    l = pd.Series(prep.arrs["low"])
    c, a = prep.arrs["close"], prep.arrs["atr"]
    hi = h.rolling(n_entry).max().shift(1).to_numpy()
    lo = l.rolling(n_entry).min().shift(1).to_numpy()
    side = np.zeros(len(c), np.int8)
    with np.errstate(invalid="ignore"):
        side[c > hi] = 1
        side[c < lo] = -1
    stop = c - side * stop_atr * a
    side[np.isnan(a)] = 0
    return side, stop


def orb_trades(frames: dict[str, pd.DataFrame], spec: Spec, or_minutes: int = 15,
               mode: str = "breakout", bias_mode: str = "none",
               stop_mode: str = "range", target_r: float | None = None):
    """Opening range breakout on 5m bars, one trade per day, flat at rth_close.

    Args:
        frames: Output of data.load_frames.
        spec: Contract spec (rth_open / rth_close, costs).
        or_minutes: Opening range length (5, 15, 30).
        mode: "breakout" (stop-entry beyond OR) or "first_candle"
              (Zarattini-Aziz style: direction of the OR candle, enter next open).
        bias_mode: "none" | "D" (trade only with the prior completed daily bias).
        stop_mode: "range" (opposite OR side) | "atr10" (10% of daily ATR14).
        target_r: Optional R-multiple target; None = hold to the close.

    Returns:
        list[Trade] with entry/exit indices into frames["5m"].

    Example:
        trades = orb_trades(frames, SPECS["NQ"], 5, "first_candle", target_r=10)
    """
    from bot.research.sim import ExitCfg, _close_trade, manage

    d = frames["D"].copy()
    d["bias"] = daily_bias(d)
    d["atr"] = atr(d["high"].to_numpy(), d["low"].to_numpy(), d["close"].to_numpy(), 14)
    df = align_htf(frames["5m"], d, ["bias", "atr"], "d_")
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    tod = _tod_minutes(df["et"])
    td = df["tdate"].to_numpy()
    dbias = df["d_bias"].fillna(0).to_numpy()
    datr = df["d_atr"].to_numpy()
    op, cl = _hm(spec.rth_open), _hm(spec.rth_close)
    day_change = np.concatenate([td[1:] != td[:-1], [True]])
    flat = (tod + 5 >= cl) | day_change
    slip = spec.slip_ticks * spec.tick
    cfg = ExitCfg(target_r=target_r)
    trades = []

    starts = np.flatnonzero(tod == op)
    seen = set()
    for s0 in starts:
        day = td[s0]
        if day in seen:
            continue
        seen.add(day)
        nbar = or_minutes // 5
        e0 = s0 + nbar  # first bar after the range
        if e0 >= len(c) or td[e0 - 1] != day or tod[e0 - 1] != op + or_minutes - 5:
            continue
        orh, orl = h[s0:e0].max(), l[s0:e0].min()
        b = dbias[e0 - 1]
        rng_atr = 0.10 * datr[e0 - 1] if np.isfinite(datr[e0 - 1]) else np.nan

        if mode == "first_candle":
            dirn = 1 if c[e0 - 1] > o[s0] else (-1 if c[e0 - 1] < o[s0] else 0)
            if dirn == 0 or (bias_mode == "D" and b != dirn):
                continue
            if td[e0] != day:
                continue
            entry = o[e0] + dirn * slip
            st = (orl if dirn > 0 else orh) if stop_mode == "range" else entry - dirn * rng_atr
            risk = dirn * (entry - st)
            if not np.isfinite(risk) or risk <= spec.tick:
                continue
            tgt = entry + dirn * target_r * risk if target_r else None
            j, px, why = manage(o, h, l, c, datr, e0, dirn, entry, st, tgt, cfg, flat, slip)
            trades.append(_close_trade(e0, j, dirn, entry, px, risk, spec, why))
            continue

        # breakout: first bar after the range whose high/low crosses the level
        up_lvl, dn_lvl = orh + spec.tick, orl - spec.tick
        for j in range(e0, len(c)):
            if td[j] != day or tod[j] + 5 > cl - 30:
                break
            hit_up, hit_dn = h[j] >= up_lvl, l[j] <= dn_lvl
            if hit_up and hit_dn:
                break  # ambiguous whipsaw bar: skip the day
            dirn = 1 if hit_up else (-1 if hit_dn else 0)
            if dirn == 0:
                continue
            if bias_mode == "D" and b != dirn:
                break
            lvl = up_lvl if dirn > 0 else dn_lvl
            entry = (max(lvl, o[j]) if dirn > 0 else min(lvl, o[j])) + dirn * slip
            st = (orl if dirn > 0 else orh) if stop_mode == "range" else entry - dirn * rng_atr
            risk = dirn * (entry - st)
            if not np.isfinite(risk) or risk <= spec.tick:
                break
            tgt = entry + dirn * target_r * risk if target_r else None
            # trigger bar: stop may hit, target may not (unknown intrabar order)
            if (dirn > 0 and l[j] <= st) or (dirn < 0 and h[j] >= st):
                trades.append(_close_trade(j, j, dirn, entry, st - dirn * slip, risk, spec, "stop"))
                break
            if flat[j]:
                trades.append(_close_trade(j, j, dirn, entry, c[j] - dirn * slip, risk, spec, "eod"))
                break
            jj, px, why = manage(o, h, l, c, datr, j + 1, dirn, entry, st, tgt, cfg, flat, slip)
            trades.append(_close_trade(j, jj, dirn, entry, px, risk, spec, why))
            break
    return trades, df
