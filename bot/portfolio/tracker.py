"""Portfolio tracker — real-time open positions, unrealized P&L, session summary.

Maintains an in-memory ledger of open positions and a running P&L log.
All updates come from the execution layer (fills, closes) — the tracker
never talks to the broker directly.

Example:
    tracker = PortfolioTracker()
    tracker.on_fill(fill)               # called after every broker fill
    tracker.on_close("MNG", exit_price) # called when a position is closed
    summary = tracker.session_summary() # called at EOD
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING

from bot.risk.engine import CONTRACTS
from bot.strategies.base import Side
from bot.utils.time_utils import session_date_str

if TYPE_CHECKING:
    from bot.execution.ibkr_broker import Fill

log = logging.getLogger(__name__)


@dataclass
class Position:
    symbol: str
    side: Side
    contracts: int
    entry_price: float
    entry_time: datetime = field(default_factory=datetime.utcnow)
    strategy: str = ""

    def unrealized_pnl(self, current_price: float) -> float:
        spec = CONTRACTS.get(self.symbol)
        tick_size = spec.tick_size if spec else 0.001
        tick_value = spec.tick_value if spec else 1.0
        ticks = (current_price - self.entry_price) / tick_size
        if self.side == Side.SHORT:
            ticks = -ticks
        return ticks * tick_value * self.contracts

    def __str__(self) -> str:
        return (
            f"{self.side.value.upper()} {self.contracts}x {self.symbol} "
            f"@ {self.entry_price:.4f} [{self.strategy}]"
        )


@dataclass
class ClosedTrade:
    symbol: str
    side: Side
    contracts: int
    entry_price: float
    exit_price: float
    realized_pnl: float
    held_minutes: float
    strategy: str
    closed_at: datetime = field(default_factory=datetime.utcnow)

    def __str__(self) -> str:
        direction = "+" if self.realized_pnl >= 0 else ""
        return (
            f"{self.side.value.upper()} {self.contracts}x {self.symbol} "
            f"{self.entry_price:.4f} → {self.exit_price:.4f} "
            f"P&L: {direction}${self.realized_pnl:.2f} ({self.held_minutes:.0f}min) "
            f"[{self.strategy}]"
        )


class PortfolioTracker:
    """Thread-safe (single-async-loop) portfolio ledger.

    Tracks:
      - Open positions keyed by symbol
      - Closed trade history for the session
      - Running realized P&L and commission

    Example:
        tracker = PortfolioTracker()
        tracker.on_fill(fill, strategy="OpeningRangeBreakout")
        pnl = tracker.unrealized_pnl({"MNG": 3.520})
        print(tracker.session_summary())
    """

    def __init__(self) -> None:
        self._open: dict[str, Position] = {}        # symbol → Position
        self._history: list[ClosedTrade] = []
        self._realized_pnl: float = 0.0
        self._commissions: float = 0.0
        self._session_date: str = session_date_str()

    # ── fill / close events ───────────────────────────────────────────────────

    def on_fill(self, fill: "Fill", strategy: str = "") -> None:
        """Record an entry fill. Opens a new position for the symbol.

        Args:
            fill: A Fill object returned by IBKRBroker.place_bracket().
            strategy: Strategy name for display purposes.
        """
        side = Side.LONG if fill.side == "BUY" else Side.SHORT
        pos = Position(
            symbol=fill.symbol,
            side=side,
            contracts=fill.contracts,
            entry_price=fill.avg_fill_price,
            strategy=strategy,
        )
        self._open[fill.symbol] = pos
        self._commissions += fill.commission
        log.info("OPENED: %s", pos)

    def on_close(
        self,
        symbol: str,
        exit_price: float,
        commission: float = 0.0,
    ) -> ClosedTrade | None:
        """Record a position close. Returns the ClosedTrade or None if no open position.

        Args:
            symbol: e.g. "MNG".
            exit_price: Actual fill price of the closing order.
            commission: Commission paid on the closing leg.
        """
        pos = self._open.pop(symbol, None)
        if pos is None:
            log.warning("on_close called for %s but no open position found", symbol)
            return None

        spec = CONTRACTS.get(symbol)
        tick_size = spec.tick_size if spec else 0.001
        tick_value = spec.tick_value if spec else 1.0

        ticks = (exit_price - pos.entry_price) / tick_size
        if pos.side == Side.SHORT:
            ticks = -ticks
        pnl = ticks * tick_value * pos.contracts - commission

        held_minutes = (datetime.utcnow() - pos.entry_time).total_seconds() / 60

        trade = ClosedTrade(
            symbol=symbol,
            side=pos.side,
            contracts=pos.contracts,
            entry_price=pos.entry_price,
            exit_price=exit_price,
            realized_pnl=pnl,
            held_minutes=held_minutes,
            strategy=pos.strategy,
        )
        self._history.append(trade)
        self._realized_pnl += pnl
        self._commissions += commission
        log.info("CLOSED: %s", trade)
        return trade

    # ── queries ───────────────────────────────────────────────────────────────

    def unrealized_pnl(self, current_prices: dict[str, float]) -> float:
        """Sum of unrealized P&L across all open positions.

        Args:
            current_prices: {symbol: current_price} mapping.
        """
        return sum(
            pos.unrealized_pnl(current_prices.get(pos.symbol, pos.entry_price))
            for pos in self._open.values()
        )

    def open_positions(self) -> list[Position]:
        return list(self._open.values())

    def is_flat(self, symbol: str | None = None) -> bool:
        if symbol:
            return symbol not in self._open
        return len(self._open) == 0

    def session_summary(self, current_prices: dict[str, float] | None = None) -> str:
        """Human-readable end-of-session summary."""
        current_prices = current_prices or {}
        total_trades = len(self._history)
        winners = [t for t in self._history if t.realized_pnl > 0]
        losers = [t for t in self._history if t.realized_pnl <= 0]
        win_rate = len(winners) / total_trades * 100 if total_trades else 0.0
        unrealized = self.unrealized_pnl(current_prices)

        lines = [
            f"📊 Session Summary — {self._session_date}",
            f"  Trades     : {total_trades}  (W: {len(winners)} / L: {len(losers)})  Win {win_rate:.0f}%",
            f"  Realized   : ${self._realized_pnl:+.2f}",
            f"  Unrealized : ${unrealized:+.2f}",
            f"  Commission : ${self._commissions:.2f}",
            f"  Net        : ${self._realized_pnl + unrealized - self._commissions:+.2f}",
        ]
        if self._history:
            lines.append("  Trades:")
            for t in self._history:
                lines.append(f"    {t}")
        if self._open:
            lines.append("  Open:")
            for pos in self._open.values():
                lines.append(f"    {pos}")
        return "\n".join(lines)

    def reset_session(self) -> None:
        """Call at the start of each new trading day."""
        self._open.clear()
        self._history.clear()
        self._realized_pnl = 0.0
        self._commissions = 0.0
        self._session_date = session_date_str()
        log.info("Portfolio tracker reset for new session %s", self._session_date)
