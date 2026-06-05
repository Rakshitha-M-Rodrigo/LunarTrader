"""Backtesting engine — replays historical bars through a strategy.

Uses the same BaseStrategy interface as the live bot. The engine feeds bars
one at a time (as if they were arriving in real-time) so the strategy code
is identical in backtest and live contexts.

Example:
    loader = IBKRHistoryLoader(port=4002)
    bars = await loader.fetch("MNG", "5 mins", "6 M")

    strategy = OpeningRangeBreakout(symbol="MNG", params={"rr_ratio": 2.0})
    engine = BacktestEngine(strategy, initial_equity=10_000)
    results = engine.run(bars)
    print(results.summary())
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import pandas as pd

from bot.risk.engine import RiskEngine, Order
from bot.strategies.base import Signal, Side

if TYPE_CHECKING:
    from bot.strategies.base import BaseStrategy

log = logging.getLogger(__name__)


@dataclass
class Trade:
    signal: Signal
    contracts: int
    entry_price: float
    exit_price: float
    pnl: float
    bars_held: int


@dataclass
class BacktestResults:
    trades: list[Trade] = field(default_factory=list)
    initial_equity: float = 10_000.0
    final_equity: float = 10_000.0

    def summary(self) -> str:
        if not self.trades:
            return "No trades generated."
        winners = [t for t in self.trades if t.pnl > 0]
        losers = [t for t in self.trades if t.pnl <= 0]
        total_pnl = sum(t.pnl for t in self.trades)
        win_rate = len(winners) / len(self.trades) * 100
        avg_win = sum(t.pnl for t in winners) / len(winners) if winners else 0
        avg_loss = sum(t.pnl for t in losers) / len(losers) if losers else 0
        return (
            f"Backtest Results\n"
            f"  Trades      : {len(self.trades)}\n"
            f"  Win rate    : {win_rate:.1f}%\n"
            f"  Total P&L   : ${total_pnl:,.2f}\n"
            f"  Avg win     : ${avg_win:,.2f}\n"
            f"  Avg loss    : ${avg_loss:,.2f}\n"
            f"  Equity start: ${self.initial_equity:,.2f}\n"
            f"  Equity end  : ${self.final_equity:,.2f}\n"
            f"  Return      : {(self.final_equity/self.initial_equity - 1)*100:.2f}%\n"
        )


class BacktestEngine:
    """Replay-based backtesting engine.

    Args:
        strategy: An instance of BaseStrategy (fresh, not yet warmed up).
        initial_equity: Starting account equity in USD.
        risk_engine: Optional custom RiskEngine. If None, a default one is created.
        slippage_ticks: Ticks of assumed slippage per entry fill (default 2).

    Example:
        engine = BacktestEngine(
            OpeningRangeBreakout("MNG", {"rr_ratio": 2.0}),
            initial_equity=10_000,
        )
        results = engine.run(bars_df)
    """

    def __init__(
        self,
        strategy: "BaseStrategy",
        initial_equity: float = 10_000.0,
        risk_engine: RiskEngine | None = None,
        slippage_ticks: int = 2,
    ) -> None:
        self._strategy = strategy
        self._equity = initial_equity
        self._initial_equity = initial_equity
        self._risk = risk_engine or RiskEngine()
        self._slippage_ticks = slippage_ticks

    def run(self, bars: pd.DataFrame) -> BacktestResults:
        """Run the full backtest over `bars`.

        Args:
            bars: Full OHLCV DataFrame (DatetimeIndex). Typically 3–12 months.

        Returns:
            BacktestResults with all trades and P&L summary.
        """
        warmup = self._strategy.warmup_bars()
        results = BacktestResults(initial_equity=self._initial_equity)
        open_order: Order | None = None
        entry_bar_idx: int = 0

        self._strategy.reset()

        for i in range(warmup, len(bars)):
            window = bars.iloc[:i + 1]
            bar = bars.iloc[i]

            # ── Check if open position should be closed ────────────────────
            if open_order is not None:
                closed_trade = self._check_exit(open_order, bar, i - entry_bar_idx)
                if closed_trade is not None:
                    results.trades.append(closed_trade)
                    self._equity += closed_trade.pnl
                    self._risk.record_pnl(closed_trade.pnl)
                    log.debug(
                        "Closed trade at bar %d: P&L $%.2f | equity $%.2f",
                        i, closed_trade.pnl, self._equity,
                    )
                    open_order = None
                    self._strategy.reset()

            # ── Only enter if flat ─────────────────────────────────────────
            if open_order is None:
                signal: Signal | None = self._strategy.on_bar(window)
                if signal and signal.side != Side.FLAT:
                    order = self._risk.approve(
                        signal,
                        account_equity=self._equity,
                        open_positions=[],
                    )
                    if order and order.contracts > 0:
                        open_order = order
                        entry_bar_idx = i
                        log.debug(
                            "Entered %s x%d @ %.4f (bar %d)",
                            order.side.value, order.contracts, order.signal.entry_price, i,
                        )

        results.final_equity = self._equity
        return results

    # ── internals ─────────────────────────────────────────────────────────────

    def _check_exit(self, order: Order, bar: pd.Series, bars_held: int) -> Trade | None:
        """Simulate stop-loss or take-profit hit during `bar` (high/low scan)."""
        from bot.risk.engine import CONTRACTS, MNG_TICK_SIZE, MNG_TICK_VALUE

        spec = CONTRACTS.get(order.symbol)
        tick_value = spec.tick_value if spec else MNG_TICK_VALUE
        tick_size = spec.tick_size if spec else MNG_TICK_SIZE

        slippage = self._slippage_ticks * tick_size
        entry = order.signal.entry_price
        stop = order.stop_loss
        target = order.take_profit
        n = order.contracts
        side = order.side

        bar_high = float(bar["high"])
        bar_low = float(bar["low"])

        if side == Side.LONG:
            if bar_low <= stop:
                exit_price = stop - slippage
                pnl = (exit_price - entry) / tick_size * tick_value * n
                return Trade(order.signal, n, entry, exit_price, pnl, bars_held)
            if bar_high >= target:
                exit_price = target - slippage
                pnl = (exit_price - entry) / tick_size * tick_value * n
                return Trade(order.signal, n, entry, exit_price, pnl, bars_held)

        elif side == Side.SHORT:
            if bar_high >= stop:
                exit_price = stop + slippage
                pnl = (entry - exit_price) / tick_size * tick_value * n
                return Trade(order.signal, n, entry, exit_price, pnl, bars_held)
            if bar_low <= target:
                exit_price = target + slippage
                pnl = (entry - exit_price) / tick_size * tick_value * n
                return Trade(order.signal, n, entry, exit_price, pnl, bars_held)

        return None

    @property
    def symbol(self) -> str:
        return self._strategy.symbol
