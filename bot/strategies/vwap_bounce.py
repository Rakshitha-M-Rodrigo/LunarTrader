"""VWAP Bounce strategy — trend-following entries off VWAP support/resistance.

Two modes share the same class:

  DAY mode (intraday, 5m bars):
    - VWAP resets at market open each session
    - Long: price pulls back to VWAP from above, bounces → enter long
    - Short: price bounces up to VWAP from below, rejects → enter short
    - Stops at VWAP ± 1σ band; target at VWAP ± 2σ or rr_ratio
    - Force-flat before close (same rule as ORB — no overnight)

  SWING mode (daily bars, anchored VWAP):
    - VWAP anchored to a user-defined significant date
      (swing low, breakout date, key support test, etc.)
    - Long: daily close tags anchored VWAP from above, bounces
    - Short: daily close breaks below anchored VWAP decisively
    - Wide stops, multi-day holds
    - No force-flat

VWAP trend context is also computed and stored at each bar — useful for
filtering other strategies (e.g. ORB long only above VWAP).

Example (day mode):
    strategy = VWAPBounce("MNG", params={
        "mode": "day",
        "bar_minutes": 5,
        "rr_ratio": 2.0,
        "touch_tolerance_std": 0.5,
    })

Example (swing mode):
    strategy = VWAPBounce("MNG", params={
        "mode": "swing",
        "anchor_date": "2025-01-06",
        "rr_ratio": 2.5,
    })
"""

from datetime import time as dtime

import numpy as np
import pandas as pd

from bot.strategies.base import BaseStrategy, Signal, Side
from bot.utils.time_utils import to_nymex
from bot.utils.eia_calendar import is_eia_blackout
from bot.utils.vwap import (
    intraday_vwap_with_bands,
    anchored_vwap_with_bands,
    vwap_trend,
)


class VWAPBounce(BaseStrategy):
    """VWAP pullback/bounce entries for day trading and swing trading.

    Params:
        mode (str): "day" (intraday, resets daily) or "swing" (anchored).
        bar_minutes (int, default 5): Bar resolution. Used in day mode.
        rr_ratio (float, default 2.0): Reward-to-risk ratio.
        touch_tolerance_std (float, default 0.5): Price must come within
            this many σ of VWAP to qualify as a "touch".
        std_bands (float, default 1.0): σ multiple for stop placement.
        close_by (dtime, default 14:30): Day-mode force-flat time.
        anchor_date (str): Swing mode only — ISO date "YYYY-MM-DD" for
            the VWAP anchor point.
        min_bounces (int, default 1): Minimum times price must have
            touched/respected VWAP before taking a bounce trade.

    Example:
        s = VWAPBounce("MNG", params={"mode": "day", "rr_ratio": 2.0})
        signal = s.on_bar(bars_df)
    """

    NAME = "VWAPBounce"

    def __init__(self, symbol: str, params: dict | None = None) -> None:
        super().__init__(symbol, params)
        self._mode: str = self.params.get("mode", "day")
        self._rr: float = self.params.get("rr_ratio", 2.0)
        self._touch_tol: float = self.params.get("touch_tolerance_std", 0.5)
        self._std_bands: float = self.params.get("std_bands", 1.0)
        self._close_by: dtime = self.params.get("close_by", dtime(14, 30))
        self._anchor_date: str = self.params.get("anchor_date", "")

        # Per-session state (day mode)
        self._traded_today: bool = False
        self._touch_count: int = 0

        # Exposed after each on_bar call — readable by other strategies
        self.current_vwap: float | None = None
        self.vwap_upper: float | None = None
        self.vwap_lower: float | None = None
        self.vwap_trend: str = "flat"   # "up" | "down" | "flat"

    def warmup_bars(self) -> int:
        if self._mode == "day":
            bar_minutes = self.params.get("bar_minutes", 5)
            return max(10, 60 // bar_minutes)  # at least 1 hour of intraday bars
        return 20  # swing: 20 daily bars

    def reset(self) -> None:
        self._traded_today = False
        self._touch_count = 0

    def on_bar(self, bars: pd.DataFrame) -> Signal | None:
        if len(bars) < self.warmup_bars():
            return None

        if self._mode == "day":
            return self._day_signal(bars)
        return self._swing_signal(bars)

    def on_position_update(self, position) -> Signal | None:
        if self._mode == "day":
            from bot.utils.time_utils import now_nymex
            if now_nymex().time() >= self._close_by and position is not None:
                return Signal(
                    side=Side.FLAT,
                    symbol=self.symbol,
                    entry_price=0.0,
                    stop_loss=0.0,
                    take_profit=0.0,
                    reason="VWAP day EOD force-flat",
                    timeframe="5m",
                    strategy=self.NAME,
                )
        return None

    # ── Day mode ──────────────────────────────────────────────────────────────

    def _day_signal(self, bars: pd.DataFrame) -> Signal | None:
        latest = bars.iloc[-1]
        bar_time = to_nymex(latest.name.to_pydatetime()).time()

        if bar_time >= self._close_by:
            return None
        if self._traded_today:
            return None

        # EIA Natural Gas Storage blackout window — Thursdays 10:15–10:45 AM ET
        if is_eia_blackout(latest.name.to_pydatetime()):
            return None

        # Compute VWAP only for today's bars
        today_mask = bars.index.normalize() == bars.index[-1].normalize()
        today_bars = bars[today_mask]
        if len(today_bars) < 3:
            return None

        vwap, upper, lower = intraday_vwap_with_bands(today_bars, n_std=self._std_bands)

        # Update public state
        self.current_vwap = float(vwap.iloc[-1])
        self.vwap_upper = float(upper.iloc[-1])
        self.vwap_lower = float(lower.iloc[-1])
        self.vwap_trend = vwap_trend(vwap, lookback=3)

        band_width = self.vwap_upper - self.vwap_lower
        if band_width <= 0:
            return None

        std = band_width / 2.0
        tolerance = self._touch_tol * std
        close = float(latest["close"])
        prev_close = float(bars.iloc[-2]["close"])

        # ── Long: price touches VWAP from above, bounces back up ──────────
        prev_touched = abs(prev_close - self.current_vwap) <= tolerance
        if prev_touched and prev_close >= self.current_vwap and close > self.current_vwap:
            self._touch_count += 1
            entry = close
            stop = self.vwap_lower - tolerance * 0.5
            risk = entry - stop
            if risk <= 0:
                return None
            target = entry + risk * self._rr
            self._traded_today = True
            return Signal(
                side=Side.LONG,
                symbol=self.symbol,
                entry_price=round(entry, 4),
                stop_loss=round(stop, 4),
                take_profit=round(target, 4),
                reason=f"VWAP day bounce long @ VWAP {self.current_vwap:.4f} (trend: {self.vwap_trend})",
                timeframe=f"{self.params.get('bar_minutes', 5)}m",
                strategy=self.NAME,
            )

        # ── Short: price touches VWAP from below, rejects back down ───────
        prev_touched_from_below = abs(prev_close - self.current_vwap) <= tolerance
        if prev_touched_from_below and prev_close <= self.current_vwap and close < self.current_vwap:
            self._touch_count += 1
            entry = close
            stop = self.vwap_upper + tolerance * 0.5
            risk = stop - entry
            if risk <= 0:
                return None
            target = entry - risk * self._rr
            self._traded_today = True
            return Signal(
                side=Side.SHORT,
                symbol=self.symbol,
                entry_price=round(entry, 4),
                stop_loss=round(stop, 4),
                take_profit=round(target, 4),
                reason=f"VWAP day rejection short @ VWAP {self.current_vwap:.4f} (trend: {self.vwap_trend})",
                timeframe=f"{self.params.get('bar_minutes', 5)}m",
                strategy=self.NAME,
            )

        return None

    # ── Swing mode ────────────────────────────────────────────────────────────

    def _swing_signal(self, bars: pd.DataFrame) -> Signal | None:
        if not self._anchor_date:
            return None

        latest = bars.iloc[-1]
        prev = bars.iloc[-2]
        curr_date = latest.name.date() if hasattr(latest.name, "date") else None

        avwap, upper, lower = anchored_vwap_with_bands(
            bars, self._anchor_date, n_std=self._std_bands
        )
        if avwap.iloc[-1] is None or np.isnan(avwap.iloc[-1]):
            return None

        self.current_vwap = float(avwap.iloc[-1])
        self.vwap_upper = float(upper.iloc[-1])
        self.vwap_lower = float(lower.iloc[-1])
        self.vwap_trend = vwap_trend(avwap.dropna(), lookback=5)

        std = (self.vwap_upper - self.vwap_lower) / 2.0
        if std <= 0:
            return None

        tolerance = self._touch_tol * std
        close = float(latest["close"])
        prev_close = float(prev["close"])

        # ── Long: anchored VWAP acting as support ────────────────────────
        tagged_support = abs(prev_close - self.current_vwap) <= tolerance
        bounced_above = close > self.current_vwap and prev_close >= self.current_vwap - tolerance
        if tagged_support and bounced_above:
            entry = close
            stop = self.vwap_lower - tolerance
            risk = entry - stop
            if risk <= 0:
                return None
            target = entry + risk * self._rr
            return Signal(
                side=Side.LONG,
                symbol=self.symbol,
                entry_price=round(entry, 4),
                stop_loss=round(stop, 4),
                take_profit=round(target, 4),
                reason=(
                    f"Anchored VWAP swing long — support bounce @ {self.current_vwap:.4f} "
                    f"(anchor: {self._anchor_date}, trend: {self.vwap_trend})"
                ),
                timeframe="1d",
                strategy=self.NAME,
            )

        # ── Short: price breaks below anchored VWAP decisively ───────────
        broke_below = prev_close > self.current_vwap and close < self.current_vwap - tolerance
        if broke_below:
            entry = close
            stop = self.current_vwap + tolerance
            risk = stop - entry
            if risk <= 0:
                return None
            target = entry - risk * self._rr
            return Signal(
                side=Side.SHORT,
                symbol=self.symbol,
                entry_price=round(entry, 4),
                stop_loss=round(stop, 4),
                take_profit=round(target, 4),
                reason=(
                    f"Anchored VWAP breakdown short — broke {self.current_vwap:.4f} "
                    f"(anchor: {self._anchor_date}, trend: {self.vwap_trend})"
                ),
                timeframe="1d",
                strategy=self.NAME,
            )

        return None
