"""TrendlineBreak4H: 4H pullback-trendline break in the direction of the daily trend.

Research-validated config (docs/research/2026-11-29_trendline_orb_research.md):
    daily bias    close > EMA50 and EMA50 rising over 5 sessions -> long only (mirror short)
    trendline     line through the last two confirmed 4H pivots (left = right = 5)
    entry         first 4H close through the pullback line (falling resistance in an
                  uptrend -> long; rising support in a downtrend -> short), at most
                  1 ATR beyond the line; market order at the next bar open
    stop          last swing low - 0.75 ATR (long) / last swing high + 0.75 ATR (short),
                  never closer than 1.5 ATR from the close
    exit          3 x ATR chandelier trail from the best close since entry, updated on
                  each completed 4H bar; 4R bracket take-profit (captures spikes
                  that would retrace through the trail; chosen on 2022-24 gold)

Signal logic is shared with bot.research.strategies.trendline_signals so live
and backtest cannot drift apart.

Example:
    strat = TrendlineBreak4H("MGC")
    sig = strat.on_bar(h4_bars)       # h4_bars from bot.data.session_bars.session_4h_bars
    stop, best = strat.trail_stop(Side.LONG, entry=3650.0, stop=3610.0, best=3650.0, bars=h4_bars)
"""

from __future__ import annotations

from datetime import timezone

import numpy as np
import pandas as pd

from bot.research.data import align_htf
from bot.research.indicators import atr, trendlines
from bot.research.strategies import Prepared, daily_bias, trendline_signals
from bot.strategies.base import BaseStrategy, Side, Signal

DEFAULTS = {
    "left": 5,
    # Stop buffer beyond the swing / line. 0.75 chosen on 2022-24 gold (plateau 0.5-1.0).
    "buf_atr": 0.75,
    "max_ext_atr": 1.0,
    "trail_atr": 3.0,
    # Take-profit at 4R (bracket limit). Chosen on 2022-24 gold: avg PF 2.66 -> 3.14;
    # 2025-26 2.27 -> 2.31. Every 3R-6R choice beat the old 10R in both periods.
    "target_r": 4.0,
    "bias": "D",
    "tick_size": 0.1,
    "atr_len": 14,
    # Asian overnight bar (22:00-02:00 ET): thin-volume breakouts there lost money
    # for gold. Its signals are taken only with >= 2x that session's usual volume
    # (adaptive, no fixed clock block). Chosen on 2022-24 gold (MGC PF 1.80 -> 2.51),
    # confirmed 2025-26 (2.13 -> 2.48). skip_sessions=() disables; gate None = hard skip.
    "skip_sessions": ((22, 2),),
    "session_vol_gate": 2.0,
}


def complete_daily_from_4h(h4: pd.DataFrame) -> pd.DataFrame:
    """Daily bars from 4H bars, keeping only sessions known to be finished.

    A session is finished when its 14:00 ET bucket is present or a later
    session has started. (Early-close holidays are therefore recognised one
    bucket later than in research; this only delays the bias update.)

    Example:
        d = complete_daily_from_4h(h4)
    """
    g = h4.groupby("tdate", sort=True)
    d = pd.DataFrame({
        "open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
        "close": g["close"].last(), "end": g["end"].last(),
        "has_last": g["et"].apply(lambda s: (s.dt.hour == 14).any()),
    }).reset_index()
    later = d["tdate"] < d["tdate"].max()
    return d[d["has_last"] | later].drop(columns="has_last").reset_index(drop=True)


class TrendlineBreak4H(BaseStrategy):
    """4H trendline break-continuation swing strategy (holds overnight).

    Args:
        symbol: e.g. "MGC".
        params: Overrides for DEFAULTS.

    Example:
        s = TrendlineBreak4H("MGC", {"tick_size": 0.1})
    """

    name = "TrendlineBreak4H"

    def __init__(self, symbol: str, params: dict | None = None) -> None:
        super().__init__(symbol, {**DEFAULTS, **(params or {})})
        self.trailing_stop: float | None = None

    def warmup_bars(self) -> int:
        """~70 sessions of 4H bars: covers EMA50 daily + 5-day slope + ATR + pivots."""
        return 420

    def evaluate(self, bars: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, Prepared]:
        """Per-bar side/stop arrays over `bars` (used by on_bar and parity tests).

        Example:
            side, stop, prep = strat.evaluate(h4)
        """
        p = self.params
        d = complete_daily_from_4h(bars)
        d["bias"] = daily_bias(d)
        df = align_htf(bars, d, ["bias"], "d_")
        df["d_bias"] = df["d_bias"].fillna(0)
        df["h4_struct"] = 0
        h, l, c = (df[k].to_numpy(float) for k in ("high", "low", "close"))
        arrs = {k: df[k].to_numpy(float) for k in ("open", "high", "low", "close")}
        arrs["atr"] = atr(h, l, c, p["atr_len"])
        tl = trendlines(h, l, c, p["left"], p["left"])
        prep = Prepared(df, arrs, tl, "4H", None, None)
        side, stop = trendline_signals(prep, "break_cont", p["bias"],
                                       buf_atr=p["buf_atr"], max_ext_atr=p["max_ext_atr"],
                                       skip_sessions=tuple(p["skip_sessions"]),
                                       session_vol_gate=p["session_vol_gate"])
        return side, stop, prep

    def on_bar(self, bars: pd.DataFrame) -> Signal | None:
        """Evaluate the latest completed 4H bar.

        Args:
            bars: Complete 4H session bars (columns open/high/low/close/end/et/tdate).

        Returns:
            Signal (entry reference = last close; executed at market) or None.
        """
        if len(bars) < self.warmup_bars():
            return None
        side, stop, prep = self.evaluate(bars)
        s = int(side[-1])
        if s == 0:
            return None
        close = self._round(float(prep.arrs["close"][-1]))
        st = float(stop[-1])
        if not np.isfinite(st):
            return None
        st = self._round(st, down=s > 0)   # round the stop away from price
        risk = s * (close - st)
        if risk <= self.params["tick_size"]:
            return None
        tp = close + s * self.params["target_r"] * risk
        ts = pd.Timestamp(bars["end"].iloc[-1]).to_pydatetime().astimezone(timezone.utc)
        return Signal(
            side=Side.LONG if s > 0 else Side.SHORT,
            symbol=self.symbol,
            entry_price=close,
            stop_loss=st,
            take_profit=self._round(tp),
            reason=f"4H pullback trendline break with daily bias ({'up' if s > 0 else 'down'})",
            timeframe="4H",
            strategy=self.name,
            timestamp=ts.replace(tzinfo=None),
        )

    def trail_stop(self, side: Side, entry: float, stop: float, best: float,
                   bars: pd.DataFrame) -> tuple[float, float]:
        """Ratchet the chandelier stop using the latest completed 4H bar.

        Mirrors bot.research.sim.manage: best close since entry, stop never loosens.

        Args:
            side: Position side.
            entry: Entry fill price (unused except as the initial best).
            stop: Current stop price.
            best: Best close since entry (pass entry on the first call).
            bars: Complete 4H bars; the last row is the bar just closed.

        Returns:
            (new_stop, new_best), rounded to tick.

        Example:
            stop, best = s.trail_stop(Side.LONG, 3650.0, 3610.0, 3650.0, h4)
        """
        h, l, c = (bars[k].to_numpy(float) for k in ("high", "low", "close"))
        a = atr(h, l, c, self.params["atr_len"])[-1]
        last = c[-1]
        k = self.params["trail_atr"]
        if np.isnan(a):
            return stop, best
        if side == Side.LONG:
            best = max(best, last)
            stop = max(stop, self._round(best - k * a, down=True))
        else:
            best = min(best, last)
            stop = min(stop, self._round(best + k * a, down=False))
        self.trailing_stop = stop
        return stop, best

    def on_position_update(self, position) -> Signal | None:
        """Exits are broker-resident (stop/target); the runner calls trail_stop()."""
        return None

    def reset(self) -> None:
        self.trailing_stop = None

    def round_price(self, px: float, down: bool | None = None) -> float:
        """Round to tick: nearest (None), down (True) or up (False)."""
        return self._round(px, down)

    def _round(self, px: float, down: bool | None = None) -> float:
        t = self.params["tick_size"]
        if down is None:
            return round(round(px / t) * t, 6)
        x = px / t
        n = np.floor(x + 1e-9) if down else np.ceil(x - 1e-9)
        return round(float(n) * t, 6)
