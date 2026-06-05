"""Unit tests for OpeningRangeBreakout strategy.

Tests operate on synthetic bar DataFrames — no IBKR connection needed.
"""

import unittest
from datetime import datetime, timezone, time as dtime

import pandas as pd

from bot.strategies.opening_range_breakout import OpeningRangeBreakout
from bot.strategies.base import Side


NY = "America/New_York"


def _bar(ts: str, open_: float, high: float, low: float, close: float) -> pd.Series:
    idx = pd.Timestamp(ts, tz="America/New_York")
    return pd.Series({"open": open_, "high": high, "low": low, "close": close, "volume": 100}, name=idx)


def _bars(rows: list[tuple]) -> pd.DataFrame:
    """rows: [(ts_str, open, high, low, close), ...]"""
    series = [_bar(*r) for r in rows]
    return pd.DataFrame(series)


class TestOpeningRangeBuilding(unittest.TestCase):
    """OR is built from the first N minutes; no signal is returned during that window."""

    def setUp(self):
        self.strategy = OpeningRangeBreakout(
            "MNG",
            params={"opening_range_minutes": 30, "bar_minutes": 5, "rr_ratio": 2.0, "tick_size": 0.001},
        )

    def test_no_signal_during_or_window(self):
        """Returns None while opening range is still being built."""
        rows = [
            ("2025-01-06 09:00", 3.50, 3.52, 3.48, 3.51),
            ("2025-01-06 09:05", 3.51, 3.54, 3.50, 3.52),
            ("2025-01-06 09:10", 3.52, 3.55, 3.51, 3.53),
        ]
        bars = _bars(rows)
        for i in range(1, len(bars) + 1):
            signal = self.strategy.on_bar(bars.iloc[:i])
            self.assertIsNone(signal)

    def test_or_locks_after_6_bars_of_5min(self):
        """After 30 min (6 bars × 5 min), OR should be locked but still no signal if no breakout."""
        rows = [
            ("2025-01-06 09:00", 3.50, 3.52, 3.48, 3.51),
            ("2025-01-06 09:05", 3.51, 3.53, 3.49, 3.50),
            ("2025-01-06 09:10", 3.50, 3.54, 3.49, 3.52),
            ("2025-01-06 09:15", 3.52, 3.55, 3.50, 3.53),
            ("2025-01-06 09:20", 3.53, 3.55, 3.51, 3.54),
            ("2025-01-06 09:25", 3.54, 3.56, 3.52, 3.55),
            # Bar after OR — price stays inside range
            ("2025-01-06 09:30", 3.55, 3.56, 3.53, 3.54),
        ]
        bars = _bars(rows)
        signal = self.strategy.on_bar(bars)
        self.assertIsNone(signal)  # no breakout yet
        self.assertTrue(self.strategy._or_locked)
        self.assertAlmostEqual(self.strategy._or_high, 3.56, places=3)
        self.assertAlmostEqual(self.strategy._or_low, 3.48, places=3)


class TestLongBreakout(unittest.TestCase):
    """Long signal fires when close exceeds OR high after the range locks."""

    def setUp(self):
        self.strategy = OpeningRangeBreakout(
            "MNG",
            params={"opening_range_minutes": 30, "bar_minutes": 5, "rr_ratio": 2.0,
                    "tick_size": 0.001, "stop_buffer_ticks": 2},
        )

    def test_long_breakout_signal(self):
        or_rows = [
            ("2025-01-06 09:00", 3.50, 3.55, 3.48, 3.51),
            ("2025-01-06 09:05", 3.51, 3.55, 3.49, 3.52),
            ("2025-01-06 09:10", 3.52, 3.55, 3.50, 3.53),
            ("2025-01-06 09:15", 3.53, 3.55, 3.51, 3.54),
            ("2025-01-06 09:20", 3.53, 3.55, 3.51, 3.54),
            ("2025-01-06 09:25", 3.53, 3.55, 3.51, 3.54),
        ]
        breakout_bar = ("2025-01-06 09:30", 3.55, 3.60, 3.55, 3.58)
        bars = _bars(or_rows + [breakout_bar])

        signal = self.strategy.on_bar(bars)

        self.assertIsNotNone(signal)
        self.assertEqual(signal.side, Side.LONG)
        self.assertAlmostEqual(signal.entry_price, 3.58, places=3)
        # stop = OR high (3.55) - 2 ticks (0.002) = 3.548
        self.assertAlmostEqual(signal.stop_loss, 3.548, places=3)
        # target = entry + risk * 2.0
        expected_risk = signal.entry_price - signal.stop_loss
        self.assertAlmostEqual(signal.take_profit, signal.entry_price + expected_risk * 2.0, places=3)

    def test_only_one_trade_per_session(self):
        """After the first signal, subsequent breakout bars return None."""
        or_rows = [
            ("2025-01-06 09:00", 3.50, 3.55, 3.48, 3.51),
            ("2025-01-06 09:05", 3.51, 3.55, 3.49, 3.52),
            ("2025-01-06 09:10", 3.52, 3.55, 3.50, 3.53),
            ("2025-01-06 09:15", 3.53, 3.55, 3.51, 3.54),
            ("2025-01-06 09:20", 3.53, 3.55, 3.51, 3.54),
            ("2025-01-06 09:25", 3.53, 3.55, 3.51, 3.54),
        ]
        bars = _bars(or_rows + [("2025-01-06 09:30", 3.55, 3.60, 3.55, 3.58)])
        self.strategy.on_bar(bars)  # first signal

        bars2 = _bars(or_rows + [
            ("2025-01-06 09:30", 3.55, 3.60, 3.55, 3.58),
            ("2025-01-06 09:35", 3.58, 3.65, 3.57, 3.64),
        ])
        signal2 = self.strategy.on_bar(bars2)
        self.assertIsNone(signal2)


class TestShortBreakout(unittest.TestCase):
    """Short signal fires when close breaks below OR low."""

    def setUp(self):
        self.strategy = OpeningRangeBreakout(
            "MNG",
            params={"opening_range_minutes": 30, "bar_minutes": 5, "rr_ratio": 2.0,
                    "tick_size": 0.001, "stop_buffer_ticks": 2},
        )

    def test_short_breakout_signal(self):
        or_rows = [
            ("2025-01-06 09:00", 3.50, 3.55, 3.48, 3.51),
            ("2025-01-06 09:05", 3.51, 3.55, 3.49, 3.52),
            ("2025-01-06 09:10", 3.52, 3.55, 3.50, 3.53),
            ("2025-01-06 09:15", 3.53, 3.55, 3.51, 3.54),
            ("2025-01-06 09:20", 3.53, 3.55, 3.51, 3.54),
            ("2025-01-06 09:25", 3.53, 3.55, 3.51, 3.54),
        ]
        breakdown_bar = ("2025-01-06 09:30", 3.48, 3.49, 3.44, 3.45)
        bars = _bars(or_rows + [breakdown_bar])

        signal = self.strategy.on_bar(bars)

        self.assertIsNotNone(signal)
        self.assertEqual(signal.side, Side.SHORT)
        self.assertAlmostEqual(signal.entry_price, 3.45, places=3)
        self.assertGreater(signal.stop_loss, signal.entry_price)  # stop above entry for shorts
        self.assertLess(signal.take_profit, signal.entry_price)   # target below entry for shorts

    def test_rr_ratio_correct(self):
        or_rows = [
            ("2025-01-06 09:00", 3.50, 3.55, 3.48, 3.51),
            ("2025-01-06 09:05", 3.51, 3.55, 3.49, 3.52),
            ("2025-01-06 09:10", 3.52, 3.55, 3.50, 3.53),
            ("2025-01-06 09:15", 3.53, 3.55, 3.51, 3.54),
            ("2025-01-06 09:20", 3.53, 3.55, 3.51, 3.54),
            ("2025-01-06 09:25", 3.53, 3.55, 3.51, 3.54),
        ]
        bars = _bars(or_rows + [("2025-01-06 09:30", 3.48, 3.49, 3.44, 3.45)])
        signal = self.strategy.on_bar(bars)
        self.assertAlmostEqual(signal.rr_ratio, 2.0, places=1)


class TestReset(unittest.TestCase):
    def test_reset_clears_session_state(self):
        strategy = OpeningRangeBreakout("MNG", params={"opening_range_minutes": 30, "bar_minutes": 5})
        strategy._or_locked = True
        strategy._traded_today = True
        strategy.reset()
        self.assertFalse(strategy._or_locked)
        self.assertFalse(strategy._traded_today)


if __name__ == "__main__":
    unittest.main()
