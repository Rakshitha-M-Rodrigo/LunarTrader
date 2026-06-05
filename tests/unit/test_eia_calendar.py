"""Unit tests for bot.utils.eia_calendar — EIA blackout window."""

import unittest
from datetime import datetime
import zoneinfo

from bot.utils.eia_calendar import is_eia_blackout, eia_blackout_description

NY = zoneinfo.ZoneInfo("America/New_York")


def _dt(date_str: str, hour: int, minute: int) -> datetime:
    """Construct a timezone-aware ET datetime."""
    return datetime(
        int(date_str[:4]),
        int(date_str[5:7]),
        int(date_str[8:10]),
        hour, minute, 0,
        tzinfo=NY,
    )


class TestIsEiaBlackout(unittest.TestCase):
    """is_eia_blackout() correctly identifies the Thursday 10:15–10:45 AM ET window."""

    # 2025-01-16 is a Thursday
    THURSDAY = "2025-01-16"
    # 2025-01-17 is a Friday
    FRIDAY = "2025-01-17"
    # 2025-01-15 is a Wednesday
    WEDNESDAY = "2025-01-15"

    # ── In-window cases (must return True) ────────────────────────────────────

    def test_blackout_at_window_start(self):
        """10:15 ET Thursday is the first minute of the blackout."""
        dt = _dt(self.THURSDAY, 10, 15)
        self.assertTrue(is_eia_blackout(dt))

    def test_blackout_at_report_time(self):
        """10:30 ET Thursday is exactly when the EIA report publishes."""
        dt = _dt(self.THURSDAY, 10, 30)
        self.assertTrue(is_eia_blackout(dt))

    def test_blackout_at_10_44(self):
        """10:44 ET Thursday is within the window."""
        dt = _dt(self.THURSDAY, 10, 44)
        self.assertTrue(is_eia_blackout(dt))

    def test_blackout_at_10_20(self):
        """10:20 ET Thursday is mid-window."""
        dt = _dt(self.THURSDAY, 10, 20)
        self.assertTrue(is_eia_blackout(dt))

    # ── Boundary / out-of-window cases (must return False) ────────────────────

    def test_not_blackout_at_10_14(self):
        """10:14 ET Thursday is one minute before the window — not blocked."""
        dt = _dt(self.THURSDAY, 10, 14)
        self.assertFalse(is_eia_blackout(dt))

    def test_not_blackout_at_10_45(self):
        """10:45 ET Thursday is the exclusive end — window is [10:15, 10:45)."""
        dt = _dt(self.THURSDAY, 10, 45)
        self.assertFalse(is_eia_blackout(dt))

    def test_not_blackout_at_10_46(self):
        """10:46 ET Thursday is after the window — not blocked."""
        dt = _dt(self.THURSDAY, 10, 46)
        self.assertFalse(is_eia_blackout(dt))

    def test_not_blackout_on_friday(self):
        """Friday 10:30 ET is not a Thursday — not blocked."""
        dt = _dt(self.FRIDAY, 10, 30)
        self.assertFalse(is_eia_blackout(dt))

    def test_not_blackout_on_wednesday(self):
        """Wednesday 10:30 ET — not blocked."""
        dt = _dt(self.WEDNESDAY, 10, 30)
        self.assertFalse(is_eia_blackout(dt))

    def test_not_blackout_thursday_morning(self):
        """Thursday 09:30 ET — morning ORB, not in blackout window."""
        dt = _dt(self.THURSDAY, 9, 30)
        self.assertFalse(is_eia_blackout(dt))

    def test_not_blackout_thursday_afternoon(self):
        """Thursday 14:00 ET — afternoon, not in blackout window."""
        dt = _dt(self.THURSDAY, 14, 0)
        self.assertFalse(is_eia_blackout(dt))

    def test_naive_datetime_treated_as_et(self):
        """A naive datetime with Thursday 10:30 values is treated as ET — blackout."""
        dt_naive = datetime(2025, 1, 16, 10, 30, 0)  # no tzinfo
        self.assertTrue(is_eia_blackout(dt_naive))

    def test_utc_datetime_converted_correctly(self):
        """A UTC datetime equivalent to Thursday 10:30 ET is identified correctly."""
        import zoneinfo as _zi
        utc = _zi.ZoneInfo("UTC")
        # 10:30 ET = 15:30 UTC (EST, UTC-5) in January
        dt_utc = datetime(2025, 1, 16, 15, 30, 0, tzinfo=utc)
        self.assertTrue(is_eia_blackout(dt_utc))


class TestEiaBlackoutDescription(unittest.TestCase):
    def test_description_is_string(self):
        desc = eia_blackout_description()
        self.assertIsInstance(desc, str)
        self.assertIn("Thursday", desc)
        self.assertIn("10:15", desc)
        self.assertIn("10:45", desc)


class TestORBIntegration(unittest.TestCase):
    """ORB on_bar() returns None during the EIA blackout window on Thursday."""

    def _make_bars(self, date_str: str, hour: int, minute: int):
        """Build a minimal ORB-ready bar set with the final bar at the given ET time."""
        import pandas as pd

        def bar(ts, o, h, l, c):
            idx = pd.Timestamp(ts, tz="America/New_York")
            return pd.Series({"open": o, "high": h, "low": l, "close": c, "volume": 100}, name=idx)

        # 6 OR bars (09:00–09:25) + one bar at the target time
        or_rows = [
            (f"{date_str} 09:00", 3.50, 3.55, 3.48, 3.51),
            (f"{date_str} 09:05", 3.51, 3.55, 3.49, 3.52),
            (f"{date_str} 09:10", 3.52, 3.55, 3.50, 3.53),
            (f"{date_str} 09:15", 3.53, 3.55, 3.51, 3.54),
            (f"{date_str} 09:20", 3.53, 3.55, 3.51, 3.54),
            (f"{date_str} 09:25", 3.53, 3.55, 3.51, 3.54),
        ]
        breakout_ts = f"{date_str} {hour:02d}:{minute:02d}"
        breakout_row = (breakout_ts, 3.55, 3.62, 3.55, 3.61)

        series = [bar(*r) for r in or_rows + [breakout_row]]
        return pd.DataFrame(series)

    def test_orb_suppressed_during_eia_blackout(self):
        """ORB returns None on Thursday 10:30 (EIA blackout) even with a valid breakout."""
        from bot.strategies.opening_range_breakout import OpeningRangeBreakout

        # 2025-01-16 is a Thursday
        bars = self._make_bars("2025-01-16", 10, 30)
        strategy = OpeningRangeBreakout(
            "MNG",
            params={"opening_range_minutes": 30, "bar_minutes": 5,
                    "rr_ratio": 2.0, "tick_size": 0.001},
        )
        signal = strategy.on_bar(bars)
        self.assertIsNone(signal, "ORB must return None during EIA blackout window")

    def test_orb_fires_on_thursday_outside_blackout(self):
        """ORB fires normally on Thursday at 09:30 (before EIA window)."""
        from bot.strategies.opening_range_breakout import OpeningRangeBreakout

        bars = self._make_bars("2025-01-16", 9, 30)
        strategy = OpeningRangeBreakout(
            "MNG",
            params={"opening_range_minutes": 30, "bar_minutes": 5,
                    "rr_ratio": 2.0, "tick_size": 0.001},
        )
        from bot.strategies.base import Side
        signal = strategy.on_bar(bars)
        self.assertIsNotNone(signal)
        self.assertEqual(signal.side, Side.LONG)


if __name__ == "__main__":
    unittest.main()
