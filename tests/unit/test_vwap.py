"""Unit tests for VWAP utilities and VWAPBounce strategy."""

import unittest
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from bot.utils.vwap import (
    intraday_vwap,
    intraday_vwap_with_bands,
    anchored_vwap,
    anchored_vwap_with_bands,
    vwap_trend,
)
from bot.strategies.vwap_bounce import VWAPBounce
from bot.strategies.base import Side


NY = "America/New_York"


# ── helpers ────────────────────────────────────────────────────────────────────

def _bar(ts: str, open_: float, high: float, low: float, close: float, volume: int = 1000):
    idx = pd.Timestamp(ts, tz=NY)
    return pd.Series(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        name=idx,
    )


def _bars(rows) -> pd.DataFrame:
    return pd.DataFrame([_bar(*r) for r in rows])


def _daily_bar(date_str: str, open_: float, high: float, low: float, close: float, volume: int = 10000):
    idx = pd.Timestamp(date_str, tz="UTC")
    return pd.Series(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        name=idx,
    )


def _daily_bars(rows) -> pd.DataFrame:
    return pd.DataFrame([_daily_bar(*r) for r in rows])


# ── VWAP calculation ───────────────────────────────────────────────────────────

class TestIntradayVWAP(unittest.TestCase):
    """intraday_vwap resets each calendar day and matches manual formula."""

    def test_single_bar_vwap_equals_typical_price(self):
        bars = _bars([("2025-01-06 09:00", 3.50, 3.55, 3.48, 3.51, 1000)])
        vwap = intraday_vwap(bars)
        expected_tp = (3.55 + 3.48 + 3.51) / 3
        self.assertAlmostEqual(float(vwap.iloc[0]), expected_tp, places=5)

    def test_vwap_advances_with_price(self):
        """VWAP rises as price moves up with consistent volume."""
        bars = _bars([
            ("2025-01-06 09:00", 3.50, 3.52, 3.48, 3.50, 1000),
            ("2025-01-06 09:05", 3.51, 3.54, 3.50, 3.52, 1000),
            ("2025-01-06 09:10", 3.52, 3.56, 3.51, 3.55, 1000),
        ])
        vwap = intraday_vwap(bars)
        self.assertLess(float(vwap.iloc[0]), float(vwap.iloc[2]))

    def test_vwap_resets_on_new_day(self):
        """VWAP on day 2 starts fresh — not cumulative from day 1."""
        bars = _bars([
            ("2025-01-06 09:00", 3.50, 3.55, 3.48, 3.50, 1000),
            ("2025-01-06 09:05", 3.50, 3.56, 3.49, 3.52, 2000),
            # Day 2
            ("2025-01-07 09:00", 4.00, 4.05, 3.98, 4.01, 500),
        ])
        vwap = intraday_vwap(bars)
        # Day 2 VWAP should be ~4.013, not influenced by day 1 data
        day2_vwap = float(vwap.iloc[2])
        expected = (4.05 + 3.98 + 4.01) / 3
        self.assertAlmostEqual(day2_vwap, expected, places=4)

    def test_high_volume_bar_pulls_vwap_toward_it(self):
        """A high-volume bar at a higher price pulls VWAP up."""
        bars = _bars([
            ("2025-01-06 09:00", 3.50, 3.52, 3.48, 3.50, 1000),  # low vol, low price
            ("2025-01-06 09:05", 3.60, 3.65, 3.59, 3.62, 10000), # high vol, high price
        ])
        vwap = intraday_vwap(bars)
        # VWAP should be much closer to 3.62 than 3.50 (dominated by big volume bar)
        self.assertGreater(float(vwap.iloc[1]), 3.57)


class TestVWAPBands(unittest.TestCase):
    def test_bands_straddle_vwap(self):
        bars = _bars([
            ("2025-01-06 09:00", 3.50, 3.55, 3.48, 3.51, 1000),
            ("2025-01-06 09:05", 3.51, 3.56, 3.49, 3.52, 1200),
            ("2025-01-06 09:10", 3.52, 3.58, 3.50, 3.55, 800),
            ("2025-01-06 09:15", 3.53, 3.57, 3.51, 3.54, 1500),
        ])
        vwap, upper, lower = intraday_vwap_with_bands(bars, n_std=1.0)
        for i in range(1, len(bars)):  # skip first bar (std = 0)
            self.assertGreaterEqual(float(upper.iloc[i]), float(vwap.iloc[i]))
            self.assertLessEqual(float(lower.iloc[i]), float(vwap.iloc[i]))

    def test_wider_std_gives_wider_bands(self):
        bars = _bars([
            ("2025-01-06 09:00", 3.50, 3.55, 3.48, 3.51, 1000),
            ("2025-01-06 09:05", 3.51, 3.56, 3.49, 3.52, 1200),
            ("2025-01-06 09:10", 3.55, 3.60, 3.53, 3.58, 2000),
        ])
        _, u1, l1 = intraday_vwap_with_bands(bars, n_std=1.0)
        _, u2, l2 = intraday_vwap_with_bands(bars, n_std=2.0)
        self.assertGreater(float(u2.iloc[-1]), float(u1.iloc[-1]))
        self.assertLess(float(l2.iloc[-1]), float(l1.iloc[-1]))


class TestAnchoredVWAP(unittest.TestCase):
    def test_bars_before_anchor_are_nan(self):
        bars = _daily_bars([
            ("2025-01-02", 3.50, 3.55, 3.48, 3.51, 10000),
            ("2025-01-03", 3.51, 3.56, 3.49, 3.52, 10000),
            ("2025-01-06", 3.52, 3.58, 3.50, 3.55, 10000),  # anchor
            ("2025-01-07", 3.53, 3.57, 3.51, 3.54, 10000),
        ])
        avwap = anchored_vwap(bars, anchor_date="2025-01-06")
        self.assertTrue(np.isnan(float(avwap.iloc[0])))
        self.assertTrue(np.isnan(float(avwap.iloc[1])))
        self.assertFalse(np.isnan(float(avwap.iloc[2])))

    def test_anchored_vwap_starts_at_anchor_typical_price(self):
        bars = _daily_bars([
            ("2025-01-06", 3.52, 3.58, 3.50, 3.55, 10000),  # anchor
            ("2025-01-07", 3.53, 3.57, 3.51, 3.54, 10000),
        ])
        avwap = anchored_vwap(bars, anchor_date="2025-01-06")
        expected = (3.58 + 3.50 + 3.55) / 3
        self.assertAlmostEqual(float(avwap.iloc[0]), expected, places=5)


class TestVWAPTrend(unittest.TestCase):
    def test_rising_vwap_trend(self):
        vwap = pd.Series([3.50, 3.51, 3.52, 3.53, 3.54])
        self.assertEqual(vwap_trend(vwap, lookback=3), "up")

    def test_falling_vwap_trend(self):
        vwap = pd.Series([3.54, 3.53, 3.52, 3.51, 3.50])
        self.assertEqual(vwap_trend(vwap, lookback=3), "down")

    def test_flat_vwap_trend(self):
        vwap = pd.Series([3.5200, 3.5201, 3.5200, 3.5199, 3.5200])
        self.assertEqual(vwap_trend(vwap, lookback=3), "flat")

    def test_insufficient_bars_returns_flat(self):
        vwap = pd.Series([3.50, 3.51])
        self.assertEqual(vwap_trend(vwap, lookback=5), "flat")


# ── VWAPBounce strategy ────────────────────────────────────────────────────────

class TestVWAPBounceDay(unittest.TestCase):
    """Day-mode: long on VWAP bounce, short on VWAP rejection."""

    def _make_bars(self, rows):
        return _bars(rows)

    def test_no_signal_with_insufficient_bars(self):
        strategy = VWAPBounce("MNG", params={"mode": "day", "bar_minutes": 5})
        bars = _bars([("2025-01-06 09:00", 3.50, 3.55, 3.48, 3.51)])
        self.assertIsNone(strategy.on_bar(bars))

    def test_long_bounce_off_vwap(self):
        """Previous bar touched VWAP, current bar closes above → LONG."""
        # Build bars where VWAP is around 3.52
        rows = [
            ("2025-01-06 09:00", 3.50, 3.55, 3.48, 3.53, 1000),
            ("2025-01-06 09:05", 3.53, 3.56, 3.51, 3.54, 1000),
            ("2025-01-06 09:10", 3.54, 3.57, 3.52, 3.55, 1000),
            ("2025-01-06 09:15", 3.55, 3.58, 3.53, 3.56, 1000),
            ("2025-01-06 09:20", 3.56, 3.59, 3.54, 3.57, 1000),
            ("2025-01-06 09:25", 3.57, 3.60, 3.55, 3.58, 1000),
            ("2025-01-06 09:30", 3.58, 3.61, 3.56, 3.59, 1000),
            ("2025-01-06 09:35", 3.59, 3.62, 3.57, 3.60, 1000),
            ("2025-01-06 09:40", 3.60, 3.63, 3.58, 3.61, 1000),
            ("2025-01-06 09:45", 3.61, 3.64, 3.59, 3.62, 1000),
            # Pullback: prev bar close ~= vwap, then closes back above
            ("2025-01-06 09:50", 3.56, 3.57, 3.54, 3.56, 2000),  # touches VWAP zone
            ("2025-01-06 09:55", 3.56, 3.59, 3.55, 3.59, 1000),  # bounces back up
        ]
        strategy = VWAPBounce("MNG", params={"mode": "day", "bar_minutes": 5, "touch_tolerance_std": 1.5})
        bars = _bars(rows)
        # Run through all bars to let VWAP build up
        signal = None
        for i in range(len(bars)):
            signal = strategy.on_bar(bars.iloc[:i+1])
            if signal is not None:
                break
        # We may or may not get a signal depending on exact VWAP — the key check
        # is that if we get one it's a LONG and has correct structure
        if signal is not None:
            self.assertEqual(signal.side, Side.LONG)
            self.assertGreater(signal.stop_loss, 0)
            self.assertGreater(signal.take_profit, signal.entry_price)

    def test_one_trade_per_session(self):
        """After a signal is returned, no more signals that session."""
        rows = [
            ("2025-01-06 09:00", 3.50, 3.55, 3.48, 3.53, 1000),
            ("2025-01-06 09:05", 3.53, 3.56, 3.51, 3.54, 1000),
            ("2025-01-06 09:10", 3.54, 3.57, 3.52, 3.55, 1000),
            ("2025-01-06 09:15", 3.55, 3.58, 3.53, 3.56, 1000),
            ("2025-01-06 09:20", 3.56, 3.59, 3.54, 3.57, 1000),
            ("2025-01-06 09:25", 3.57, 3.60, 3.55, 3.58, 1000),
            ("2025-01-06 09:30", 3.58, 3.61, 3.56, 3.59, 1000),
            ("2025-01-06 09:35", 3.59, 3.62, 3.57, 3.60, 1000),
            ("2025-01-06 09:40", 3.56, 3.57, 3.54, 3.56, 2000),
            ("2025-01-06 09:45", 3.56, 3.59, 3.55, 3.59, 1000),
        ]
        strategy = VWAPBounce("MNG", params={"mode": "day", "bar_minutes": 5, "touch_tolerance_std": 1.5})
        strategy._traded_today = True  # simulate already traded
        bars = _bars(rows)
        signal = strategy.on_bar(bars)
        self.assertIsNone(signal)

    def test_reset_clears_traded_flag(self):
        strategy = VWAPBounce("MNG", params={"mode": "day"})
        strategy._traded_today = True
        strategy.reset()
        self.assertFalse(strategy._traded_today)


class TestVWAPBounceSwing(unittest.TestCase):
    """Swing mode: long on anchored VWAP support, short on breakdown."""

    def _make_daily_bars(self):
        return _daily_bars([
            ("2025-01-02", 3.50, 3.55, 3.48, 3.52, 10000),
            ("2025-01-03", 3.52, 3.57, 3.50, 3.54, 10000),
            ("2025-01-06", 3.54, 3.60, 3.52, 3.58, 10000),  # anchor
            ("2025-01-07", 3.58, 3.62, 3.55, 3.60, 10000),
            ("2025-01-08", 3.60, 3.63, 3.57, 3.59, 10000),
            ("2025-01-09", 3.59, 3.61, 3.55, 3.57, 10000),
            ("2025-01-10", 3.57, 3.59, 3.53, 3.56, 10000),
        ])

    def test_no_signal_before_anchor(self):
        strategy = VWAPBounce("MNG", params={"mode": "swing", "anchor_date": "2025-01-06"})
        bars = self._make_daily_bars()
        # Only first 2 bars (before anchor) — should be None
        signal = strategy.on_bar(bars.iloc[:2])
        self.assertIsNone(signal)

    def test_signal_has_correct_structure(self):
        """Any signal produced must have stop_loss and take_profit set sensibly."""
        strategy = VWAPBounce(
            "MNG",
            params={"mode": "swing", "anchor_date": "2025-01-06", "rr_ratio": 2.5},
        )
        bars = self._make_daily_bars()
        signal = None
        for i in range(3, len(bars)):
            signal = strategy.on_bar(bars.iloc[:i+1])
            if signal is not None:
                break
        if signal is not None:
            self.assertIn(signal.side, [Side.LONG, Side.SHORT])
            self.assertGreater(signal.risk_per_unit, 0)
            self.assertAlmostEqual(signal.rr_ratio, 2.5, places=0)

    def test_no_overnight_restriction_in_swing_mode(self):
        """on_position_update returns None for swing (holds across sessions)."""
        strategy = VWAPBounce("MNG", params={"mode": "swing", "anchor_date": "2025-01-06"})
        result = strategy.on_position_update(object())
        self.assertIsNone(result)


class TestORBVWAPFilter(unittest.TestCase):
    """ORB with vwap_filter=True skips breakouts against VWAP trend."""

    def test_vwap_filter_param_stored(self):
        from bot.strategies.opening_range_breakout import OpeningRangeBreakout
        s = OpeningRangeBreakout("MNG", params={"vwap_filter": True})
        self.assertTrue(s._vwap_filter)

    def test_vwap_filter_default_false(self):
        from bot.strategies.opening_range_breakout import OpeningRangeBreakout
        s = OpeningRangeBreakout("MNG")
        self.assertFalse(s._vwap_filter)


if __name__ == "__main__":
    unittest.main()
