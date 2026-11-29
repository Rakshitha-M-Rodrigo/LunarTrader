"""Performance metrics for research trade lists.

Example:
    m = summarize(trades, df, spec, mask=oos_mask)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from bot.research.sim import Trade
from bot.research.specs import Spec


def summarize(trades: list[Trade], df: pd.DataFrame, spec: Spec,
              mask: np.ndarray | None = None) -> dict:
    """Stats for trades whose entry bar is inside `mask` (all if None).

    Dollar figures are for 1 contract, net of slippage and fees.
    Sharpe uses daily $ P&L over every trading date in the window (zeros included).

    Args:
        trades: Trades from the simulator.
        df: Frame the trade indices point into (needs `tdate`).
        spec: Contract spec for point value.
        mask: Bool array over df rows selecting the window.

    Example:
        is_stats = summarize(trades, prep.df, spec, ~oos)
    """
    td = df["tdate"].to_numpy()
    if mask is None:
        mask = np.ones(len(df), bool)
    sel = [t for t in trades if mask[t.entry_idx]]
    days = np.unique(td[mask])
    out = {"trades": len(sel)}
    if not sel or len(days) == 0:
        out.update(win=np.nan, pf=np.nan, avg_r=np.nan, net_usd=0.0, max_dd_usd=0.0,
                   sharpe=np.nan, long_usd=0.0, short_usd=0.0, years=len(days) / 252)
        return out
    pts = np.array([t.pnl_pts for t in sel])
    usd = pts * spec.point_value
    r = np.array([t.r for t in sel])
    gains, losses = usd[usd > 0].sum(), -usd[usd < 0].sum()
    exit_days = td[[t.exit_idx for t in sel]]
    daily = pd.Series(usd, index=exit_days).groupby(level=0).sum()
    daily = daily.reindex(days, fill_value=0.0)
    eq = daily.cumsum().to_numpy()
    dd = (np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:] - eq).max()
    sd = daily.std()
    sides = np.array([t.side for t in sel])
    out.update(
        win=float((usd > 0).mean()),
        pf=float(gains / losses) if losses > 0 else np.inf,
        avg_r=float(r.mean()),
        net_usd=float(usd.sum()),
        max_dd_usd=float(dd),
        sharpe=float(daily.mean() / sd * np.sqrt(252)) if sd > 0 else np.nan,
        long_usd=float(usd[sides > 0].sum()),
        short_usd=float(usd[sides < 0].sum()),
        years=len(days) / 252,
    )
    return out
