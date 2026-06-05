"""Trend Line Swing strategy — long-term / swing trades.

Logic:
    1. Trend lines are defined as two anchor points (date, price) in config.
       The strategy projects each line to today's price using linear interpolation.
    2. Support bounce: daily close tags a support line from above (within tolerance)
       then closes back above it → LONG.
    3. Resistance breakdown: daily close breaks below a support line that was
       previously holding → SHORT.
    4. Stop is placed beyond the trend line (outside the bounce zone).
       Target is set at the next opposing trend line or rr_ratio * risk.
    5. Multiple sessions hold: position is NOT force-flattened each day.
       on_position_update trails stop as the trend line advances in time.
"""

from dataclasses import dataclass
from datetime import datetime, date
import pandas as pd

from bot.strategies.base import BaseStrategy, Signal, Side


@dataclass
class TrendLine:
    """A straight line defined by two price anchors.

    Example:
        TrendLine(
            name="NG support 1",
            kind="support",
            p1=("2024-10-01", 2.800),
            p2=("2025-01-15", 3.100),
        )
    """

    name: str
    kind: str                           # "support" | "resistance"
    p1: tuple[str, float]               # (ISO-date, price)
    p2: tuple[str, float]               # (ISO-date, price)

    def price_at(self, target_date: date) -> float:
        """Linear projection of the trend line to `target_date`."""
        d1 = datetime.strptime(self.p1[0], "%Y-%m-%d").date()
        d2 = datetime.strptime(self.p2[0], "%Y-%m-%d").date()
        p1_price, p2_price = self.p1[1], self.p2[1]
        total_days = (d2 - d1).days
        if total_days == 0:
            return p1_price
        elapsed = (target_date - d1).days
        return p1_price + (p2_price - p1_price) * (elapsed / total_days)


class TrendLineSwing(BaseStrategy):
    """Swing trades off hand-drawn trend lines imported from config.

    Params (passed via `params` dict):
        trendlines (list[TrendLine]): Trend lines exported from TradingView analysis.
        bounce_tolerance_pct (float, default 0.005): How close price must come
            to the line to qualify as a "tag" (0.5% of line price).
        rr_ratio (float, default 2.5): Reward-to-risk for take-profit when no
            opposing line exists nearby.
        stop_buffer_pct (float, default 0.008): Stop placed this far beyond the line
            (0.8% of line price).

    Example:
        lines = [
            TrendLine("NG support", "support", ("2024-10-01", 2.80), ("2025-03-01", 3.10)),
        ]
        strategy = TrendLineSwing(symbol="MNG", params={"trendlines": lines})
    """

    NAME = "TrendLineSwing"

    def __init__(self, symbol: str, params: dict | None = None) -> None:
        super().__init__(symbol, params)
        self._lines: list[TrendLine] = self.params.get("trendlines", [])
        self._bounce_tol: float = self.params.get("bounce_tolerance_pct", 0.005)
        self._rr: float = self.params.get("rr_ratio", 2.5)
        self._stop_buf: float = self.params.get("stop_buffer_pct", 0.008)

        self._prev_close: float | None = None
        self.trailing_stop: float | None = None   # updated by on_position_update

    def warmup_bars(self) -> int:
        return 5  # just needs 2 bars (prev close + current) but 5 is safe

    def on_bar(self, bars: pd.DataFrame) -> Signal | None:
        if len(bars) < 2:
            return None

        prev_bar = bars.iloc[-2]
        curr_bar = bars.iloc[-1]
        curr_date = curr_bar.name.date() if hasattr(curr_bar.name, "date") else None
        prev_close = float(prev_bar["close"])
        curr_close = float(curr_bar["close"])

        for line in self._lines:
            line_price = line.price_at(curr_date) if curr_date else None
            if line_price is None:
                continue
            tolerance = line_price * self._bounce_tol
            stop_buf = line_price * self._stop_buf

            if line.kind == "support":
                tagged = abs(prev_close - line_price) <= tolerance
                closed_above = curr_close > line_price
                if tagged and closed_above:
                    entry = curr_close
                    stop = line_price - stop_buf
                    risk = entry - stop
                    target = entry + risk * self._rr
                    return Signal(
                        side=Side.LONG,
                        symbol=self.symbol,
                        entry_price=round(entry, 4),
                        stop_loss=round(stop, 4),
                        take_profit=round(target, 4),
                        reason=f"Bounce off support '{line.name}' at {line_price:.3f}",
                        timeframe="1d",
                        strategy=self.NAME,
                    )

                breakdown = prev_close >= line_price and curr_close < line_price - tolerance
                if breakdown:
                    entry = curr_close
                    stop = line_price + stop_buf
                    risk = stop - entry
                    target = entry - risk * self._rr
                    return Signal(
                        side=Side.SHORT,
                        symbol=self.symbol,
                        entry_price=round(entry, 4),
                        stop_loss=round(stop, 4),
                        take_profit=round(target, 4),
                        reason=f"Breakdown below support '{line.name}' at {line_price:.3f}",
                        timeframe="1d",
                        strategy=self.NAME,
                    )

            elif line.kind == "resistance":
                tagged = abs(prev_close - line_price) <= tolerance
                closed_below = curr_close < line_price
                if tagged and closed_below:
                    entry = curr_close
                    stop = line_price + stop_buf
                    risk = stop - entry
                    target = entry - risk * self._rr
                    return Signal(
                        side=Side.SHORT,
                        symbol=self.symbol,
                        entry_price=round(entry, 4),
                        stop_loss=round(stop, 4),
                        take_profit=round(target, 4),
                        reason=f"Rejection at resistance '{line.name}' at {line_price:.3f}",
                        timeframe="1d",
                        strategy=self.NAME,
                    )

        return None

    def on_position_update(self, position) -> Signal | None:
        """Trail the stop as the trend line advances in time.

        Projects each trend line to the CURRENT date and moves the stop to just
        below (long) or above (short) the current projected line price. This
        converts the fixed stop placed at entry into a time-based trailing stop
        that follows the trend line's slope day by day.

        No FLAT signal is ever returned here — closing is handled by the
        backtest engine or live broker when stop / target is hit.

        Args:
            position: An open Position object with at minimum:
                - position.side  — "LONG" or "SHORT" (str or Side enum)
                - position.symbol — instrument symbol

        Returns:
            A Signal with Side.FLAT if the trailing stop logic decides to exit,
            or None if the position should be maintained as-is. Currently
            returns None — the trailing stop price is computed and stored on
            `self.trailing_stop` for the execution layer to pick up; the
            engine itself does not emit a FLAT signal on trailing stop updates
            because the stop order already lives at the broker.

        Example:
            strategy = TrendLineSwing("MNG", params={"trendlines": lines})
            signal = strategy.on_bar(bars)
            # ... position opens at the broker ...
            # On each new daily bar:
            updated = strategy.on_position_update(open_position)
            # updated is None; strategy.trailing_stop has the new stop price
        """
        if position is None or not self._lines:
            return None

        # Determine today's projected trend line price for the active line
        from datetime import date as date_type
        today = date_type.today()

        side_value = getattr(position, "side", None)
        # Normalise to uppercase string for comparison ("LONG" / "SHORT").
        # Side enum values are lowercase ("long", "short") so we always upper().
        if hasattr(side_value, "value"):
            side_str = side_value.value.upper()
        else:
            side_str = str(side_value).upper()

        # Find the first matching line (support for LONG; support or resistance for SHORT)
        for line in self._lines:
            line_price = line.price_at(today)
            stop_buf = line_price * self._stop_buf

            if side_str == "LONG" and line.kind == "support":
                # Trail stop below current support line projection
                self.trailing_stop = round(line_price - stop_buf, 4)
                break
            elif side_str == "SHORT" and line.kind in ("support", "resistance"):
                # Trail stop above current resistance / broken-support line projection
                self.trailing_stop = round(line_price + stop_buf, 4)
                break

        # The stop price update is read by the live execution layer or backtest
        # via strategy.trailing_stop. No FLAT signal is emitted here — the
        # broker stop-order handles the actual exit.
        return None
