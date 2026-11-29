"""Bar-level trade simulator with conservative fill rules and full costs.

Fill rules (pessimistic on purpose):
- Signal on bar t close -> market entry at open[t+1] + slippage.
- Stop-entry (ORB): fill at max(level, open) + slippage on the trigger bar;
  on the trigger bar only the stop can be hit, never the target.
- If a bar touches both stop and target, the stop wins.
- Stop exits fill at the worse of stop / bar open (gaps) minus slippage.
- Targets are limit orders: no slippage, fill at target.
- Commission + fees on both sides are deducted from every trade.

Example:
    trades = run_signals(arrs, side, stop, spec, ExitCfg(target_r=2.0))
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bot.research.specs import Spec


@dataclass(frozen=True)
class ExitCfg:
    """Exit rules.

    Args:
        target_r: Take-profit at this multiple of initial risk (None = no target).
        trail_atr: Chandelier trail at N x ATR from the best close since entry (None = off).
        max_bars: Exit at close after this many bars (None = unlimited).
    """

    target_r: float | None = 2.0
    trail_atr: float | None = None
    max_bars: int | None = None


@dataclass
class Trade:
    entry_idx: int
    exit_idx: int
    side: int
    entry: float
    exit: float
    risk: float
    pnl_pts: float      # net of slippage and fees, in points per contract
    r: float            # pnl_pts / risk
    reason: str


def manage(o, h, l, c, a, j0: int, side: int, entry: float, stop: float,
           target: float | None, cfg: ExitCfg, flat: np.ndarray | None,
           slip: float, first_bar_target: bool = True) -> tuple[int, float, str]:
    """Walk bars from j0 until an exit fires.

    Returns:
        (exit_index, exit_price_before_fees, reason)

    Example:
        j, px, why = manage(o, h, l, c, a, 101, 1, 2000.0, 1990.0, 2020.0, ExitCfg(), None, 0.1)
    """
    n = len(c)
    best = entry
    for j in range(j0, n):
        if side > 0:
            if l[j] <= stop:
                return j, min(stop, o[j]) - slip, "stop"
            if target is not None and h[j] >= target and (j > j0 or first_bar_target):
                return j, max(target, o[j]) if o[j] > target and j > j0 else target, "target"
        else:
            if h[j] >= stop:
                return j, max(stop, o[j]) + slip, "stop"
            if target is not None and l[j] <= target and (j > j0 or first_bar_target):
                return j, min(target, o[j]) if o[j] < target and j > j0 else target, "target"
        if flat is not None and flat[j]:
            return j, c[j] - side * slip, "eod"
        if cfg.max_bars is not None and j - j0 + 1 >= cfg.max_bars:
            return j, c[j] - side * slip, "time"
        if cfg.trail_atr is not None and not np.isnan(a[j]):
            if side > 0:
                best = max(best, c[j])
                stop = max(stop, best - cfg.trail_atr * a[j])
            else:
                best = min(best, c[j])
                stop = min(stop, best + cfg.trail_atr * a[j])
    return n - 1, c[n - 1] - side * slip, "end"


def _close_trade(i, j, side, entry, exit_px, risk, spec: Spec, reason) -> Trade:
    fees_pts = 2 * spec.fee_side / spec.point_value
    pnl = side * (exit_px - entry) - fees_pts
    return Trade(i, j, side, entry, exit_px, risk, pnl, pnl / risk, reason)


def run_signals(arrs: dict[str, np.ndarray], side: np.ndarray, stop: np.ndarray,
                spec: Spec, cfg: ExitCfg, flat: np.ndarray | None = None,
                allow: np.ndarray | None = None) -> list[Trade]:
    """Simulate next-open entries from per-bar signals, one position at a time.

    Args:
        arrs: dict with "open", "high", "low", "close", "atr" numpy arrays.
        side: +1 long / -1 short / 0 none, decided at bar close.
        stop: Initial stop price for each signal bar.
        spec: Contract spec (slippage, fees).
        cfg: Exit rules.
        flat: Optional bool array; force exit at that bar's close (intraday).
        allow: Optional bool array; entry bar (t+1) must be allowed.

    Returns:
        List of Trade.

    Example:
        trades = run_signals(arrs, side, stop, SPECS["MGC"], ExitCfg(2.0))
    """
    o, h, l, c, a = (arrs[k] for k in ("open", "high", "low", "close", "atr"))
    slip = spec.slip_ticks * spec.tick
    n = len(c)
    trades: list[Trade] = []
    t = 0
    sig_idx = np.flatnonzero(side != 0)
    k = 0
    while k < len(sig_idx):
        t = sig_idx[k]
        k += 1
        e = t + 1
        if e >= n:
            break
        if allow is not None and not allow[e]:
            continue
        if flat is not None and flat[t]:
            continue  # signal on the flatten bar: skip
        s = int(side[t])
        entry = o[e] + s * slip
        st = stop[t]
        risk = s * (entry - st)
        if not np.isfinite(risk) or risk <= spec.tick:
            continue
        target = entry + s * cfg.target_r * risk if cfg.target_r else None
        j, px, why = manage(o, h, l, c, a, e, s, entry, st, target, cfg, flat, slip)
        trades.append(_close_trade(e, j, s, entry, px, risk, spec, why))
        while k < len(sig_idx) and sig_idx[k] < j:  # a signal on the exit bar's close may re-enter
            k += 1
    return trades
