"""Unit tests for PortfolioTracker."""

import unittest
from dataclasses import dataclass

from bot.portfolio.tracker import PortfolioTracker
from bot.strategies.base import Side


@dataclass
class _MockFill:
    order_id: int = 1
    symbol: str = "MNG"
    side: str = "BUY"
    contracts: int = 3
    avg_fill_price: float = 3.500
    commission: float = 2.10


class TestPortfolioFillAndClose(unittest.TestCase):
    """Basic fill → close cycle."""

    def setUp(self):
        self.tracker = PortfolioTracker()

    def test_on_fill_opens_position(self):
        fill = _MockFill(side="BUY", avg_fill_price=3.500, contracts=3)
        self.tracker.on_fill(fill, strategy="ORB")
        self.assertFalse(self.tracker.is_flat("MNG"))
        pos = self.tracker.open_positions()[0]
        self.assertEqual(pos.side, Side.LONG)
        self.assertEqual(pos.contracts, 3)
        self.assertAlmostEqual(pos.entry_price, 3.500)

    def test_on_close_removes_position(self):
        self.tracker.on_fill(_MockFill(side="BUY", avg_fill_price=3.500, contracts=3))
        self.tracker.on_close("MNG", exit_price=3.560)
        self.assertTrue(self.tracker.is_flat("MNG"))

    def test_winning_long_pnl(self):
        """3 contracts, entry 3.500, exit 3.560 → 60 ticks × $1/tick × 3 = $180."""
        self.tracker.on_fill(_MockFill(side="BUY", avg_fill_price=3.500, contracts=3, commission=2.10))
        trade = self.tracker.on_close("MNG", exit_price=3.560, commission=2.10)
        self.assertIsNotNone(trade)
        self.assertAlmostEqual(trade.realized_pnl, 180.0 - 2.10, places=1)

    def test_losing_long_pnl(self):
        """Entry 3.500, exit 3.470 (stop hit) → -30 ticks × $1/tick × 3 = -$90."""
        self.tracker.on_fill(_MockFill(side="BUY", avg_fill_price=3.500, contracts=3, commission=0))
        trade = self.tracker.on_close("MNG", exit_price=3.470, commission=0)
        self.assertAlmostEqual(trade.realized_pnl, -90.0, places=1)

    def test_short_winning_pnl(self):
        """Short: entry 3.500, exit 3.440 → +60 ticks × $1/tick × 2 = +$120."""
        fill = _MockFill(side="SELL", avg_fill_price=3.500, contracts=2, commission=0)
        self.tracker.on_fill(fill)
        trade = self.tracker.on_close("MNG", exit_price=3.440, commission=0)
        self.assertAlmostEqual(trade.realized_pnl, 120.0, places=1)

    def test_close_unknown_symbol_returns_none(self):
        result = self.tracker.on_close("UNKNOWN", exit_price=3.50)
        self.assertIsNone(result)


class TestUnrealizedPnl(unittest.TestCase):
    def test_unrealized_moves_with_price(self):
        tracker = PortfolioTracker()
        tracker.on_fill(_MockFill(side="BUY", avg_fill_price=3.500, contracts=2, commission=0))
        # Price moved up 20 ticks = +$20 per contract × 2 = +$40
        pnl = tracker.unrealized_pnl({"MNG": 3.520})
        self.assertAlmostEqual(pnl, 40.0, places=1)

    def test_unrealized_zero_if_no_price_provided(self):
        tracker = PortfolioTracker()
        tracker.on_fill(_MockFill(side="BUY", avg_fill_price=3.500, contracts=2, commission=0))
        pnl = tracker.unrealized_pnl({})  # no current price → defaults to entry
        self.assertAlmostEqual(pnl, 0.0, places=1)


class TestSessionSummary(unittest.TestCase):
    def test_summary_shows_win_rate(self):
        tracker = PortfolioTracker()
        # Trade 1: win
        tracker.on_fill(_MockFill(side="BUY", avg_fill_price=3.500, contracts=1, commission=0))
        tracker.on_close("MNG", 3.560, commission=0)
        # Trade 2: loss (need to re-open)
        tracker.on_fill(_MockFill(side="BUY", avg_fill_price=3.560, contracts=1, commission=0))
        tracker.on_close("MNG", 3.530, commission=0)
        summary = tracker.session_summary()
        self.assertIn("2", summary)    # 2 trades
        self.assertIn("50%", summary)  # 50% win rate


class TestReset(unittest.TestCase):
    def test_reset_clears_everything(self):
        tracker = PortfolioTracker()
        tracker.on_fill(_MockFill(side="BUY"))
        tracker.reset_session()
        self.assertTrue(tracker.is_flat())
        self.assertEqual(tracker._realized_pnl, 0.0)


if __name__ == "__main__":
    unittest.main()
