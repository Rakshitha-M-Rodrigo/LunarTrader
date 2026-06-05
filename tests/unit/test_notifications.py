"""Unit tests for notification dispatcher.

No real HTTP calls — aiohttp is mocked. Tests verify correct message
formatting and that both channels receive every broadcast.
"""

import asyncio
import unittest
from dataclasses import dataclass
from unittest.mock import AsyncMock, patch

from bot.notifications.dispatcher import NotificationDispatcher
from bot.notifications.discord import DiscordNotifier
from bot.notifications.telegram import TelegramNotifier
from bot.portfolio.tracker import ClosedTrade
from bot.strategies.base import Side


@dataclass
class _MockFill:
    order_id: int = 1
    symbol: str = "MNG"
    side: str = "BUY"
    contracts: int = 3
    avg_fill_price: float = 3.500
    commission: float = 2.10


def _run(coro):
    return asyncio.get_event_loop().run_until_complete(coro)


class TestDispatcherBroadcast(unittest.TestCase):
    """Dispatcher calls all registered notifiers."""

    def test_all_notifiers_receive_message(self):
        n1 = AsyncMock()
        n2 = AsyncMock()
        n1.send = AsyncMock()
        n2.send = AsyncMock()
        dispatcher = NotificationDispatcher([n1, n2])
        _run(dispatcher._broadcast("hello"))
        n1.send.assert_awaited_once_with("hello")
        n2.send.assert_awaited_once_with("hello")

    def test_failed_notifier_does_not_block_others(self):
        """If one notifier raises, the rest still receive the message."""
        failing = AsyncMock()
        failing.send = AsyncMock(side_effect=RuntimeError("network down"))
        ok = AsyncMock()
        ok.send = AsyncMock()
        dispatcher = NotificationDispatcher([failing, ok])
        _run(dispatcher._broadcast("test"))
        ok.send.assert_awaited_once()


class TestDispatcherMessageFormatting(unittest.TestCase):
    """on_fill, on_close, on_error produce expected message fragments."""

    def setUp(self):
        self.sent = []
        notifier = AsyncMock()

        async def capture(msg):
            self.sent.append(msg)

        notifier.send = capture
        self.dispatcher = NotificationDispatcher([notifier])

    def test_on_fill_long_contains_symbol_and_price(self):
        fill = _MockFill(side="BUY", avg_fill_price=3.500)
        _run(self.dispatcher.on_fill(fill, strategy="ORB"))
        msg = self.sent[0]
        self.assertIn("MNG", msg)
        self.assertIn("3.5000", msg)
        self.assertIn("LONG", msg)

    def test_on_fill_short_label(self):
        fill = _MockFill(side="SELL", avg_fill_price=3.480)
        _run(self.dispatcher.on_fill(fill))
        self.assertIn("SHORT", self.sent[0])

    def test_on_close_winner_contains_checkmark(self):
        trade = ClosedTrade(
            symbol="MNG", side=Side.LONG, contracts=3,
            entry_price=3.500, exit_price=3.560,
            realized_pnl=180.0, held_minutes=45, strategy="ORB",
        )
        _run(self.dispatcher.on_close(trade))
        self.assertIn("✅", self.sent[0])
        self.assertIn("+$180.00", self.sent[0])

    def test_on_close_loser_contains_cross(self):
        trade = ClosedTrade(
            symbol="MNG", side=Side.LONG, contracts=3,
            entry_price=3.500, exit_price=3.470,
            realized_pnl=-90.0, held_minutes=12, strategy="ORB",
        )
        _run(self.dispatcher.on_close(trade))
        self.assertIn("❌", self.sent[0])

    def test_on_error_contains_error_text(self):
        _run(self.dispatcher.on_error("Connection timed out"))
        self.assertIn("Connection timed out", self.sent[0])

    def test_on_kill_switch_contains_amounts(self):
        _run(self.dispatcher.on_kill_switch(realized_loss=-300.0, limit=300.0))
        self.assertIn("300.00", self.sent[0])
        self.assertIn("Kill Switch", self.sent[0])


class TestDiscordSplit(unittest.TestCase):
    def test_long_message_is_split(self):
        long_msg = "x" * 5000
        chunks = DiscordNotifier._split(long_msg)
        self.assertGreater(len(chunks), 1)
        for c in chunks:
            self.assertLessEqual(len(c), 1900)

    def test_short_message_not_split(self):
        msg = "short message"
        chunks = DiscordNotifier._split(msg)
        self.assertEqual(len(chunks), 1)


class TestTelegramSkipsWhenUnconfigured(unittest.TestCase):
    def test_no_send_when_token_empty(self):
        notifier = TelegramNotifier(bot_token="", chat_id="")
        # Should complete without error or HTTP call
        with patch("aiohttp.ClientSession") as mock_session:
            _run(notifier.send("hello"))
            mock_session.assert_not_called()


if __name__ == "__main__":
    unittest.main()
