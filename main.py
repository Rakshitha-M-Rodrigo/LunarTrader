"""
LunarTrader — entry point.

Paper trading mode (default): connects to IB Gateway on port 4002.
Runs OpeningRangeBreakout on MNG (Micro Natural Gas futures).

Notifications fire on every fill, close, kill-switch, error, and EOD summary.
Both Telegram and Discord are active when configured in .env.
"""

import asyncio
import logging
from datetime import time as dtime

from bot.config.loader import load_config
from bot.utils.logger import setup_logging
from bot.utils.time_utils import now_nymex

from bot.strategies.opening_range_breakout import OpeningRangeBreakout
from bot.strategies.base import Signal, Side
from bot.risk.engine import RiskEngine, Order

from bot.data.feeds.ibkr_feed import IBKRFeed
from bot.execution.ibkr_broker import IBKRBroker, Fill

from bot.portfolio.tracker import PortfolioTracker
from bot.notifications.telegram import TelegramNotifier
from bot.notifications.discord import DiscordNotifier
from bot.notifications.dispatcher import NotificationDispatcher


_EOD_SUMMARY_TIME = dtime(16, 0)    # Send session summary at 4:00 PM NY


def _build_dispatcher(config) -> NotificationDispatcher:
    notifiers = []
    if config.telegram_bot_token and config.telegram_chat_id:
        notifiers.append(TelegramNotifier(config.telegram_bot_token, config.telegram_chat_id))
    if config.discord_webhook_url:
        notifiers.append(DiscordNotifier(config.discord_webhook_url, config.discord_username))
    return NotificationDispatcher(notifiers)


async def run(config) -> None:
    log = logging.getLogger(__name__)
    log.info("LunarTrader starting — environment: %s", config.environment)

    dispatcher = _build_dispatcher(config)
    tracker = PortfolioTracker()
    risk = RiskEngine(
        max_risk_per_trade_pct=config.max_risk_per_trade_pct,
        daily_loss_limit_pct=config.daily_loss_limit_pct,
        max_open_positions=config.max_open_positions,
        max_contracts_per_symbol=config.max_contracts_per_symbol,
    )
    strategy = OpeningRangeBreakout(
        symbol="MNG",
        params={
            "opening_range_minutes": 30,
            "bar_minutes": 5,
            "rr_ratio": 2.0,
            "tick_size": 0.001,
            "stop_buffer_ticks": 2,
        },
    )

    broker = IBKRBroker(
        host=config.ibkr_host,
        port=config.ibkr_port,
        client_id=config.ibkr_client_id,
    )
    await broker.connect()
    await dispatcher.on_session_start(config.environment)

    _eod_sent = False

    async def on_bar(symbol: str, bars) -> None:
        nonlocal _eod_sent

        # ── EOD summary (once per session after 4 PM) ─────────────────────
        now = now_nymex().time()
        if now >= _EOD_SUMMARY_TIME and not _eod_sent:
            _eod_sent = True
            current_prices = {symbol: float(bars.iloc[-1]["close"])}
            await dispatcher.on_session_summary(tracker, current_prices)
            strategy.reset()
            tracker.reset_session()
            return

        # ── Check open position for exit signals ─────────────────────────
        if not tracker.is_flat(symbol):
            open_pos = next((p for p in tracker.open_positions() if p.symbol == symbol), None)
            close_signal = strategy.on_position_update(open_pos)
            if close_signal and close_signal.side == Side.FLAT:
                # Flatten at the broker (cancels only this symbol's bracket legs, then
                # sends a market order). Previously this only cancelled orders account-wide,
                # leaving the position open with no stop.
                exit_price = await broker.close_position(symbol)
                if exit_price is None:
                    if await broker.position_qty(symbol) != 0:
                        await dispatcher.on_error(
                            f"{symbol}: exit fill not confirmed — position may still be open")
                        return
                    exit_price = await broker.last_fill_price(symbol) or float(bars.iloc[-1]["close"])
                trade = tracker.on_close(symbol, exit_price)
                if trade:
                    risk.record_pnl(trade.realized_pnl)
                    await dispatcher.on_close(trade)
                strategy.reset()
                _eod_sent = False
            return

        # ── Generate entry signal ─────────────────────────────────────────
        signal: Signal | None = strategy.on_bar(bars)
        if signal is None:
            return

        equity = await broker.account_equity()
        margin = await broker.available_margin()
        positions = await broker.open_positions()

        order: Order | None = risk.approve(signal, equity, positions, margin)
        if order is None:
            return

        fills = await broker.place_bracket(order)
        for fill in fills:
            if fill.side in ("BUY", "SELL"):  # entry leg only
                tracker.on_fill(fill, strategy=signal.strategy)
                await dispatcher.on_fill(fill, strategy=signal.strategy)

    feed = IBKRFeed(
        host=config.ibkr_host,
        port=config.ibkr_port,
        client_id=config.ibkr_client_id + 1,
        history_bars=200,
    )
    await feed.subscribe("MNG", bar_minutes=5, callback=on_bar)

    try:
        await feed.run_forever()
    except Exception as exc:
        log.error("Fatal error: %s", exc)
        await dispatcher.on_error(str(exc))
        raise


def main() -> None:
    config = load_config()
    setup_logging(config.log_level)
    asyncio.run(run(config))


if __name__ == "__main__":
    main()
