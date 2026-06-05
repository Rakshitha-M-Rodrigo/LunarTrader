"""Opening Range Breakout (ORB) strategy — short-term / day trades only.

Logic:
    1. First `opening_range_minutes` of the session define the opening range (OR).
    2. Once the OR is locked, watch for a bar close above OR high (long) or
       below OR low (short).
    3. Entry at the breakout close price. Stop inside the range by
       `stop_buffer_ticks` ticks. Target = entry ± risk * rr_ratio.
    4. One trade per session. Position is always flat before session close.

This strategy never overnight-holds — the RiskEngine enforces this too, but
the strategy itself returns a FLAT signal before `close_by` time.
"""

from datetime import time as dtime
import pandas as pd

from bot.strategies.base import BaseStrategy, Signal, Side
from bot.utils.time_utils import to_nymex
from bot.utils.eia_calendar import is_eia_blackout


class OpeningRangeBreakout(BaseStrategy):
    """ORB on any instrument. Designed for MNG 5-minute bars on NYMEX.

    Params (passed via `params` dict):
        opening_range_minutes (int, default 30): Length of the opening range window.
        rr_ratio (float, default 2.0): Reward-to-risk for take-profit.
        stop_buffer_ticks (int, default 2): How many ticks inside the range the stop sits.
        tick_size (float, default 0.001): Instrument tick size (MNG = 0.001).
        session_open (dtime, default 09:00 NY): Exchange session open time.
        close_by (dtime, default 14:30 NY): Force-flat before this time.
        vwap_filter (bool, default False): When True, only take breakouts that
            align with the intraday VWAP trend — long breakouts only when VWAP
            is rising or flat, short breakouts only when VWAP is falling or flat.
            Reduces false breakouts significantly but filters out some winners.

    Example:
        strategy = OpeningRangeBreakout(
            symbol="MNG",
            params={
                "opening_range_minutes": 30,
                "rr_ratio": 2.0,
                "stop_buffer_ticks": 2,
                "tick_size": 0.001,
                "vwap_filter": True,   # only breakouts aligned with VWAP trend
            },
        )
        signal = strategy.on_bar(bars_df)
    """

    NAME = "OpeningRangeBreakout"

    def __init__(self, symbol: str, params: dict | None = None) -> None:
        super().__init__(symbol, params)
        self._or_minutes: int = self.params.get("opening_range_minutes", 30)
        self._rr: float = self.params.get("rr_ratio", 2.0)
        self._stop_buffer: int = self.params.get("stop_buffer_ticks", 2)
        self._tick_size: float = self.params.get("tick_size", 0.001)
        self._session_open: dtime = self.params.get("session_open", dtime(9, 0))
        self._close_by: dtime = self.params.get("close_by", dtime(14, 30))
        self._vwap_filter: bool = self.params.get("vwap_filter", False)

        # per-session state
        self._or_high: float | None = None
        self._or_low: float | None = None
        self._or_locked: bool = False
        self._traded_today: bool = False
        self._last_bars = None  # retained for VWAP filter inside _check_breakout

    def warmup_bars(self) -> int:
        minutes_per_bar = self.params.get("bar_minutes", 5)
        return (self._or_minutes // minutes_per_bar) + 2

    def reset(self) -> None:
        self._or_high = None
        self._or_low = None
        self._or_locked = False
        self._traded_today = False

    def on_bar(self, bars: pd.DataFrame) -> Signal | None:
        if bars.empty:
            return None

        latest = bars.iloc[-1]
        bar_time = to_nymex(latest.name.to_pydatetime()).time()

        if bar_time >= self._close_by:
            return None

        if self._traded_today:
            return None

        if not self._or_locked:
            self._build_opening_range(bars)
            if not self._or_locked:
                return None  # not enough bars to lock the range yet

        # Bar must be strictly after the OR window before we check breakouts.
        # This guard also handles the backtest pattern where on_bar is called
        # once with the full growing window (OR + breakout bar together).
        or_end_minutes = self._session_open.hour * 60 + self._session_open.minute + self._or_minutes
        or_end_time = dtime(or_end_minutes // 60, or_end_minutes % 60)
        if bar_time < or_end_time:
            return None

        # EIA Natural Gas Storage blackout window — Thursdays 10:15–10:45 AM ET
        if is_eia_blackout(latest.name.to_pydatetime()):
            return None

        self._last_bars = bars  # expose to _check_breakout for VWAP filter
        return self._check_breakout(latest, bar_time)

    def on_position_update(self, position) -> Signal | None:
        """Flatten before close_by to prevent overnight holds."""
        from bot.utils.time_utils import now_nymex
        if now_nymex().time() >= self._close_by and position is not None:
            return Signal(
                side=Side.FLAT,
                symbol=self.symbol,
                entry_price=0.0,
                stop_loss=0.0,
                take_profit=0.0,
                reason="ORB EOD force-flat before session close",
                timeframe="5m",
                strategy=self.NAME,
            )
        return None

    # ── internals ─────────────────────────────────────────────────────────────

    def _build_opening_range(self, bars: pd.DataFrame) -> None:
        bar_minutes = self.params.get("bar_minutes", 5)
        or_bars_needed = self._or_minutes // bar_minutes

        or_bars = self._or_bars(bars)
        if len(or_bars) < or_bars_needed:
            return

        self._or_high = float(or_bars["high"].max())
        self._or_low = float(or_bars["low"].min())
        self._or_locked = True

    def _or_bars(self, bars: pd.DataFrame) -> pd.DataFrame:
        """Return only bars that fall within the opening range window."""
        open_ts = bars.index[0].replace(
            hour=self._session_open.hour,
            minute=self._session_open.minute,
            second=0,
            microsecond=0,
        )
        cutoff = open_ts + pd.Timedelta(minutes=self._or_minutes)
        return bars[(bars.index >= open_ts) & (bars.index < cutoff)]

    def _check_breakout(self, bar, bar_time: dtime) -> Signal | None:
        if self._or_high is None or self._or_low is None:
            return None

        close = float(bar["close"])
        stop_offset = self._stop_buffer * self._tick_size

        # VWAP trend filter — skip breakouts that trade against the VWAP trend
        vwap_trend_label = "flat"
        if self._vwap_filter and hasattr(bar, "name"):
            from bot.utils.vwap import intraday_vwap, vwap_trend as _vwap_trend
            # bar.name is the index timestamp; we need the full bars — stored on self if available
            # The filter uses self._last_bars set by on_bar before calling _check_breakout
            if self._last_bars is not None:
                today_mask = self._last_bars.index.normalize() == self._last_bars.index[-1].normalize()
                today_bars = self._last_bars[today_mask]
                if len(today_bars) >= 3:
                    vwap_series = intraday_vwap(today_bars)
                    vwap_trend_label = _vwap_trend(vwap_series, lookback=3)

        # Long breakout — close above OR high
        if close > self._or_high:
            # VWAP filter: skip long if VWAP is clearly falling
            if self._vwap_filter and vwap_trend_label == "down":
                return None
            entry = close
            stop = self._or_high - stop_offset
            risk = entry - stop
            target = entry + risk * self._rr
            self._traded_today = True
            vwap_note = f" [VWAP {vwap_trend_label}]" if self._vwap_filter else ""
            return Signal(
                side=Side.LONG,
                symbol=self.symbol,
                entry_price=round(entry, 4),
                stop_loss=round(stop, 4),
                take_profit=round(target, 4),
                reason=f"ORB long breakout above {self._or_high:.3f}{vwap_note}",
                timeframe="5m",
                strategy=self.NAME,
            )

        # Short breakout — close below OR low
        if close < self._or_low:
            # VWAP filter: skip short if VWAP is clearly rising
            if self._vwap_filter and vwap_trend_label == "up":
                return None
            entry = close
            stop = self._or_low + stop_offset
            risk = stop - entry
            target = entry - risk * self._rr
            self._traded_today = True
            vwap_note = f" [VWAP {vwap_trend_label}]" if self._vwap_filter else ""
            return Signal(
                side=Side.SHORT,
                symbol=self.symbol,
                entry_price=round(entry, 4),
                stop_loss=round(stop, 4),
                take_profit=round(target, 4),
                reason=f"ORB short breakdown below {self._or_low:.3f}{vwap_note}",
                timeframe="5m",
                strategy=self.NAME,
            )

        return None
