"""Notification dispatcher — routes trading events to all configured channels.

Single entry point for all alerts. Wires together multiple BaseNotifier
instances and formats messages for each event type.

Example:
    dispatcher = NotificationDispatcher([
        TelegramNotifier(token, chat_id),
        DiscordNotifier(webhook_url),
    ])
    await dispatcher.on_fill(trade, fill)
    await dispatcher.on_error("Connection lost to IB Gateway")
    await dispatcher.on_session_summary(tracker)
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from bot.notifications.base import BaseNotifier

if TYPE_CHECKING:
    from bot.execution.ibkr_broker import Fill
    from bot.portfolio.tracker import ClosedTrade, PortfolioTracker

log = logging.getLogger(__name__)


class NotificationDispatcher:
    """Routes structured trading events to all registered notifiers.

    Args:
        notifiers: List of BaseNotifier instances (Telegram, Discord, etc.).
            Empty list = notifications silently disabled.

    Example:
        dispatcher = NotificationDispatcher([telegram, discord])
        await dispatcher.on_fill(fill, strategy="OpeningRangeBreakout")
    """

    def __init__(self, notifiers: list[BaseNotifier]) -> None:
        self._notifiers = notifiers

    # ── event handlers ────────────────────────────────────────────────────────

    async def on_fill(self, fill: "Fill", strategy: str = "") -> None:
        """Alert when an entry order fills."""
        direction = "🟢 LONG" if fill.side == "BUY" else "🔴 SHORT"
        msg = (
            f"*Trade Filled*\n"
            f"{direction} `{fill.contracts}x {fill.symbol}` @ `{fill.avg_fill_price:.4f}`\n"
            f"Strategy: {strategy}"
        )
        await self._broadcast(msg)

    async def on_close(self, trade: "ClosedTrade") -> None:
        """Alert when a position closes."""
        pnl_icon = "✅" if trade.realized_pnl > 0 else "❌"
        sign = "+" if trade.realized_pnl >= 0 else ""
        msg = (
            f"*Position Closed* {pnl_icon}\n"
            f"`{trade.contracts}x {trade.symbol}` "
            f"{trade.entry_price:.4f} → {trade.exit_price:.4f}\n"
            f"P&L: `{sign}${trade.realized_pnl:.2f}` over {trade.held_minutes:.0f} min\n"
            f"Strategy: {trade.strategy}"
        )
        await self._broadcast(msg)

    async def on_kill_switch(self, realized_loss: float, limit: float) -> None:
        """Alert when the daily loss kill switch fires."""
        msg = (
            f"⛔ *Kill Switch Triggered*\n"
            f"Daily loss `${abs(realized_loss):.2f}` exceeded limit `${limit:.2f}`\n"
            f"No new entries for the rest of the session."
        )
        await self._broadcast(msg)

    async def on_error(self, message: str) -> None:
        """Alert on unexpected errors (connection drops, rejected orders, etc.)."""
        msg = f"⚠️ *LunarTrader Error*\n```\n{message}\n```"
        await self._broadcast(msg)

    async def on_session_start(self, environment: str) -> None:
        msg = f"🚀 *LunarTrader Started* — `{environment}` mode"
        await self._broadcast(msg)

    async def on_session_summary(self, tracker: "PortfolioTracker", current_prices: dict | None = None) -> None:
        """Send the end-of-day P&L summary."""
        summary = tracker.session_summary(current_prices or {})
        # Convert plain-text summary to monospace block for both Telegram + Discord
        msg = f"```\n{summary}\n```"
        await self._broadcast(msg)

    # ── internals ─────────────────────────────────────────────────────────────

    async def _broadcast(self, message: str) -> None:
        for notifier in self._notifiers:
            try:
                await notifier.send(message)
            except Exception as exc:
                log.warning("Notifier %s failed: %s", type(notifier).__name__, exc)
