"""Indicators: ATR, EMA, confirmed pivots and automatic trendlines.

All outputs at index t use only bars <= t (pivots become visible R bars late).

Example:
    tl = trendlines(high, low, close, atr_arr, left=5, right=5)
    tl["sup"][t]   # rising support line value at bar t (NaN when none)
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def ema(x: np.ndarray, n: int) -> np.ndarray:
    """Exponential moving average (pandas adjust=False).

    Example:
        e = ema(close, 50)
    """
    return pd.Series(x).ewm(span=n, adjust=False, min_periods=n).mean().to_numpy()


def atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, n: int = 14) -> np.ndarray:
    """Wilder ATR.

    Example:
        a = atr(h, l, c, 14)
    """
    prev = np.concatenate([[close[0]], close[:-1]])
    tr = np.maximum(high - low, np.maximum(abs(high - prev), abs(low - prev)))
    return pd.Series(tr).ewm(alpha=1 / n, adjust=False, min_periods=n).mean().to_numpy()


def pivots(high: np.ndarray, low: np.ndarray, left: int, right: int
           ) -> tuple[np.ndarray, np.ndarray]:
    """Mark swing highs/lows at their own bar (not yet the confirmation bar).

    A pivot high at i has high[i] strictly greater than the `left` bars before
    and >= the `right` bars after. It is only knowable at bar i + right.

    Returns:
        (is_pivot_high, is_pivot_low) boolean arrays.

    Example:
        ph, pl = pivots(h, l, 5, 5)
    """
    n = len(high)
    ph = np.zeros(n, bool)
    pl = np.zeros(n, bool)
    if n < left + right + 1:
        return ph, pl
    win = left + right + 1
    hv = np.lib.stride_tricks.sliding_window_view(high, win)
    lv = np.lib.stride_tricks.sliding_window_view(low, win)
    c_h = hv[:, left]
    c_l = lv[:, left]
    ok_h = (c_h > hv[:, :left].max(axis=1)) & (c_h >= hv[:, left + 1:].max(axis=1))
    ok_l = (c_l < lv[:, :left].min(axis=1)) & (c_l <= lv[:, left + 1:].min(axis=1))
    ph[left:n - right] = ok_h
    pl[left:n - right] = ok_l
    return ph, pl


def trendlines(high: np.ndarray, low: np.ndarray, close: np.ndarray,
               left: int = 5, right: int = 5) -> dict[str, np.ndarray]:
    """Automatic two-pivot trendlines, causal.

    At each bar t (after pivots confirmed by t):
      sup       value of the line through the last two pivot lows when the
                second is higher (rising support), else NaN
      sup_brk   True if any close since the line formed was below it
      res       value of the line through the last two pivot highs when the
                second is lower (falling resistance), else NaN
      res_brk   True if any close since the line formed was above it
      struct    +1 higher-high & higher-low, -1 lower-high & lower-low, 0 mixed
      last_pl / last_ph   most recent confirmed pivot low / high price

    Example:
        tl = trendlines(h, l, c, 5, 5)
    """
    n = len(close)
    ph, pl = pivots(high, low, left, right)
    sup = np.full(n, np.nan)
    res = np.full(n, np.nan)
    sup_brk = np.zeros(n, bool)
    res_brk = np.zeros(n, bool)
    struct = np.zeros(n, np.int8)
    last_pl = np.full(n, np.nan)
    last_ph = np.full(n, np.nan)

    lows: list[int] = []
    highs: list[int] = []
    s_slope = s_i = s_p = None
    r_slope = r_i = r_p = None
    s_broken = r_broken = False

    for t in range(n):
        i = t - right
        if i >= 0:
            if pl[i]:
                lows.append(i)
                if len(lows) >= 2 and low[lows[-1]] > low[lows[-2]]:
                    a, b = lows[-2], lows[-1]
                    s_slope = (low[b] - low[a]) / (b - a)
                    s_i, s_p = b, low[b]
                    # line must not already be violated between b and t
                    seg = np.arange(b, t)
                    s_broken = bool((close[b:t] < s_p + s_slope * (seg - b)).any())
                else:
                    s_slope = None
            if ph[i]:
                highs.append(i)
                if len(highs) >= 2 and high[highs[-1]] < high[highs[-2]]:
                    a, b = highs[-2], highs[-1]
                    r_slope = (high[b] - high[a]) / (b - a)
                    r_i, r_p = b, high[b]
                    seg = np.arange(b, t)
                    r_broken = bool((close[b:t] > r_p + r_slope * (seg - b)).any())
                else:
                    r_slope = None

        if s_slope is not None:
            v = s_p + s_slope * (t - s_i)
            sup[t] = v
            sup_brk[t] = s_broken   # state BEFORE this bar's close
            if close[t] < v:
                s_broken = True
        if r_slope is not None:
            v = r_p + r_slope * (t - r_i)
            res[t] = v
            res_brk[t] = r_broken
            if close[t] > v:
                r_broken = True

        if lows:
            last_pl[t] = low[lows[-1]]
        if highs:
            last_ph[t] = high[highs[-1]]
        if len(lows) >= 2 and len(highs) >= 2:
            hh = high[highs[-1]] > high[highs[-2]]
            hl = low[lows[-1]] > low[lows[-2]]
            if hh and hl:
                struct[t] = 1
            elif not hh and not hl:
                struct[t] = -1

    return {"sup": sup, "sup_brk": sup_brk, "res": res, "res_brk": res_brk,
            "struct": struct, "last_pl": last_pl, "last_ph": last_ph}
