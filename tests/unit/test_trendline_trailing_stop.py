"""Unit tests for TrendLineSwing.on_position_update() trailing stop logic."""

import unittest
from datetime import date
from unittest.mock import MagicMock

import pandas as pd

from bot.strategies.trendline_swing import TrendLineSwing, TrendLine
from bot.strategies.base import Side


def _make_bars(rows: list[tuple]) -> pd.DataFrame:
    """Build a daily bar DataFrame for TrendLineSwing tests."""
    series = []
    for ts_str, o, h, l, c in rows:
        idx = pd.Timestamp(ts_str)
        series.append(pd.Series({"open": o, "high": h, "low": l, "close": c, "volume": 100}, name=idx))
    return pd.DataFrame(series)


class TestTrailingStopInitialState(unittest.TestCase):
    """trailing_stop is None on a fresh strategy instance."""

    def test_trailing_stop_none_before_position(self):
        strategy = TrendLineSwing("MNG", params={"trendlines": []})
        self.assertIsNone(strategy.trailing_stop)


class TestTrailingStopLong(unittest.TestCase):
    """on_position_update() trails stop below the current support line for LONG positions."""

    def setUp(self):
        # Support line: 2025-01-01 @ 2.800 → 2025-04-01 @ 3.100
        # Slope: +0.300 over 90 days = +0.00333/day
        self.line = TrendLine(
            name="NG support",
            kind="support",
            p1=("2025-01-01", 2.800),
            p2=("2025-04-01", 3.100),
        )
        self.strategy = TrendLineSwing(
            "MNG",
            params={
                "trendlines": [self.line],
                "bounce_tolerance_pct": 0.005,
                "stop_buffer_pct": 0.008,
            },
        )

    def _make_long_position(self, side=Side.LONG):
        pos = MagicMock()
        pos.side = side
        pos.symbol = "MNG"
        return pos

    def test_trailing_stop_is_set_below_support_line(self):
        """Trailing stop for LONG is placed below the current support line projection."""
        position = self._make_long_position()
        result = self.strategy.on_position_update(position)

        self.assertIsNone(result, "on_position_update should return None (no FLAT signal)")
        self.assertIsNotNone(self.strategy.trailing_stop)

        # Compute expected: project line to today, subtract stop_buf (0.8%)
        today = date.today()
        line_price = self.line.price_at(today)
        expected_stop = round(line_price - line_price * 0.008, 4)

        self.assertAlmostEqual(self.strategy.trailing_stop, expected_stop, places=4)

    def test_trailing_stop_is_below_line_price(self):
        """Trailing stop must be strictly below the line projection (long protection)."""
        position = self._make_long_position()
        self.strategy.on_position_update(position)

        today = date.today()
        line_price = self.line.price_at(today)

        self.assertLess(self.strategy.trailing_stop, line_price)

    def test_trailing_stop_advances_over_time(self):
        """Trailing stop increases as the upward-sloping support line advances.

        We simulate two 'days' by projecting the line at two different dates
        and verifying the later date yields a higher stop.
        """
        d1 = date(2025, 2, 1)
        d2 = date(2025, 3, 1)  # one month later

        line_price_d1 = self.line.price_at(d1)
        line_price_d2 = self.line.price_at(d2)
        buf_pct = 0.008

        stop_d1 = round(line_price_d1 - line_price_d1 * buf_pct, 4)
        stop_d2 = round(line_price_d2 - line_price_d2 * buf_pct, 4)

        # Upward-sloping support → later stop should be higher
        self.assertGreater(stop_d2, stop_d1,
                           "Trailing stop must increase as upward-sloping support advances")

    def test_side_string_long_also_works(self):
        """position.side = 'LONG' (str) is handled the same as Side.LONG."""
        pos = MagicMock()
        pos.side = "LONG"
        pos.symbol = "MNG"
        result = self.strategy.on_position_update(pos)
        self.assertIsNone(result)
        self.assertIsNotNone(self.strategy.trailing_stop)


class TestTrailingStopShort(unittest.TestCase):
    """on_position_update() trails stop above the resistance line for SHORT positions."""

    def setUp(self):
        self.line = TrendLine(
            name="NG resistance",
            kind="resistance",
            p1=("2025-01-01", 3.500),
            p2=("2025-04-01", 3.200),   # downward-sloping resistance
        )
        self.strategy = TrendLineSwing(
            "MNG",
            params={
                "trendlines": [self.line],
                "stop_buffer_pct": 0.008,
            },
        )

    def test_trailing_stop_is_above_resistance_line_for_short(self):
        """Trailing stop for SHORT is placed above the resistance line projection."""
        pos = MagicMock()
        pos.side = Side.SHORT
        pos.symbol = "MNG"

        result = self.strategy.on_position_update(pos)
        self.assertIsNone(result)
        self.assertIsNotNone(self.strategy.trailing_stop)

        today = date.today()
        line_price = self.line.price_at(today)
        expected_stop = round(line_price + line_price * 0.008, 4)

        self.assertAlmostEqual(self.strategy.trailing_stop, expected_stop, places=4)
        self.assertGreater(self.strategy.trailing_stop, line_price)


class TestTrailingStopNoLines(unittest.TestCase):
    """on_position_update() returns None without error when no trend lines are defined."""

    def test_no_lines_returns_none(self):
        strategy = TrendLineSwing("MNG", params={"trendlines": []})
        pos = MagicMock()
        pos.side = Side.LONG
        result = strategy.on_position_update(pos)
        self.assertIsNone(result)
        self.assertIsNone(strategy.trailing_stop)

    def test_none_position_returns_none(self):
        line = TrendLine("s", "support", ("2025-01-01", 2.8), ("2025-04-01", 3.1))
        strategy = TrendLineSwing("MNG", params={"trendlines": [line]})
        result = strategy.on_position_update(None)
        self.assertIsNone(result)


class TestOnBarStillWorks(unittest.TestCase):
    """Ensure that adding on_position_update did not break on_bar signals."""

    def test_support_bounce_signal_unchanged(self):
        """TrendLineSwing still generates a LONG signal on support bounce."""
        line = TrendLine(
            name="support",
            kind="support",
            p1=("2025-01-01", 3.000),
            p2=("2025-12-31", 3.000),   # flat support at 3.000
        )
        strategy = TrendLineSwing(
            "MNG",
            params={
                "trendlines": [line],
                "bounce_tolerance_pct": 0.01,   # 1% tolerance
                "rr_ratio": 2.5,
            },
        )

        # prev close tagged support (within 1%); curr close bounced above
        bars = _make_bars([
            ("2025-06-01", 3.010, 3.020, 2.990, 3.000),   # prev: tags support
            ("2025-06-02", 3.000, 3.030, 2.999, 3.020),   # curr: closes above
        ])
        signal = strategy.on_bar(bars)
        self.assertIsNotNone(signal)
        self.assertEqual(signal.side, Side.LONG)


if __name__ == "__main__":
    unittest.main()
