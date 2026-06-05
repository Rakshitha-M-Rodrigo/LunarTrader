"""Unit tests for RiskEngine — sizing math, kill switch, caps."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

from bot.risk.engine import RiskEngine, CONTRACTS
from bot.strategies.base import Signal, Side


def _signal(
    side: Side = Side.LONG,
    entry: float = 3.500,
    stop: float = 3.470,
    target: float = 3.560,
    strategy: str = "OpeningRangeBreakout",
) -> Signal:
    return Signal(
        side=side,
        symbol="MNG",
        entry_price=entry,
        stop_loss=stop,
        take_profit=target,
        reason="test signal",
        timeframe="5m",
        strategy=strategy,
    )


class TestContractSizing(unittest.TestCase):
    """Fixed-fraction sizing for MNG contracts."""

    def setUp(self):
        self.engine = RiskEngine(max_risk_per_trade_pct=0.01, daily_loss_limit_pct=0.03)

    def test_mng_sizing_basic(self):
        """$10k account, 1% risk, 30-tick stop → 3 contracts."""
        # entry=3.500, stop=3.470 → 30 ticks × $1.00 = $30/contract
        # risk budget = $10,000 × 0.01 = $100 → floor(100/30) = 3
        sig = _signal(entry=3.500, stop=3.470, target=3.560)
        order = self.engine.approve(sig, account_equity=10_000, open_positions=[])
        self.assertIsNotNone(order)
        self.assertEqual(order.contracts, 3)

    def test_tight_stop_gives_more_contracts(self):
        """Tighter stop → more contracts (same risk budget)."""
        # 10-tick stop → $10/contract → floor(100/10) = 10, but capped at 5
        sig = _signal(entry=3.500, stop=3.490, target=3.520)
        order = self.engine.approve(sig, account_equity=10_000, open_positions=[])
        self.assertIsNotNone(order)
        self.assertEqual(order.contracts, 5)  # hit max_contracts cap

    def test_wide_stop_small_account_zero_contracts(self):
        """If risk budget doesn't cover even 1 contract, signal is rejected."""
        # $1000 account, 1% risk = $10; 50-tick stop = $50/contract → 0 contracts
        sig = _signal(entry=3.500, stop=3.450, target=3.600)
        order = self.engine.approve(sig, account_equity=1_000, open_positions=[])
        self.assertIsNone(order)

    def test_max_contracts_cap(self):
        """Sizing never exceeds max_contracts_per_symbol."""
        engine = RiskEngine(max_risk_per_trade_pct=0.10, max_contracts_per_symbol=5)
        sig = _signal(entry=3.500, stop=3.499, target=3.510)  # 1-tick stop → huge sizing
        order = engine.approve(sig, account_equity=100_000, open_positions=[])
        self.assertIsNotNone(order)
        self.assertLessEqual(order.contracts, 5)


class TestKillSwitch(unittest.TestCase):
    """Daily loss limit blocks new entries."""

    def setUp(self):
        # Ensure clean state file
        state_file = Path("logs/risk_state.json")
        state_file.parent.mkdir(exist_ok=True)
        state_file.write_text("{}")
        self.engine = RiskEngine(max_risk_per_trade_pct=0.01, daily_loss_limit_pct=0.03)

    def test_kill_switch_fires_after_3pct_loss(self):
        """After recording 3% daily loss, all new signals are rejected."""
        equity = 10_000
        with patch("bot.risk.engine.session_date_str", return_value="2025-01-06"):
            self.engine._refresh_day("2025-01-06", equity)
            self.engine.record_pnl(-300.0)  # 3% of $10k

            sig = _signal()
            order = self.engine.approve(sig, account_equity=equity, open_positions=[])
        self.assertIsNone(order)

    def test_kill_switch_resets_next_day(self):
        """Kill switch clears when a new trading day starts."""
        equity = 10_000
        with patch("bot.risk.engine.session_date_str", return_value="2025-01-06"):
            self.engine._refresh_day("2025-01-06", equity)
            self.engine.record_pnl(-300.0)

        # New day — kill switch should reset
        with patch("bot.risk.engine.session_date_str", return_value="2025-01-07"):
            sig = _signal()
            order = self.engine.approve(sig, account_equity=equity, open_positions=[])
        self.assertIsNotNone(order)

    def test_state_persists_to_disk(self):
        """Daily P&L state is written to disk so restarts don't bypass it."""
        equity = 10_000
        with patch("bot.risk.engine.session_date_str", return_value="2025-01-06"):
            self.engine._refresh_day("2025-01-06", equity)
            self.engine.record_pnl(-150.0)

        state = json.loads(Path("logs/risk_state.json").read_text())
        self.assertEqual(state.get("realized_pnl"), -150.0)


class TestPositionCap(unittest.TestCase):
    def test_rejects_when_max_positions_reached(self):
        engine = RiskEngine(max_open_positions=2)
        fake_positions = [object(), object()]  # 2 positions already open
        sig = _signal()
        order = engine.approve(sig, account_equity=10_000, open_positions=fake_positions)
        self.assertIsNone(order)


class TestFlatSignalAlwaysApproved(unittest.TestCase):
    def test_flat_passes_kill_switch(self):
        engine = RiskEngine(daily_loss_limit_pct=0.03)
        state_file = Path("logs/risk_state.json")
        state_file.parent.mkdir(exist_ok=True)
        state_file.write_text("{}")

        with patch("bot.risk.engine.session_date_str", return_value="2025-01-06"):
            engine._refresh_day("2025-01-06", 10_000)
            engine.record_pnl(-300.0)

            flat_sig = _signal(side=Side.FLAT)
            order = engine.approve(flat_sig, account_equity=10_000, open_positions=[])
        self.assertIsNotNone(order)  # FLAT always passes


if __name__ == "__main__":
    unittest.main()
