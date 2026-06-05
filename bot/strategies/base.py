from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime
import pandas as pd


class Side(str, Enum):
    LONG = "long"
    SHORT = "short"
    FLAT = "flat"


@dataclass(frozen=True)
class Signal:
    """A strategy's trading intent.

    Broker-agnostic — no quantity or broker-specific fields.
    The RiskEngine converts this into a sized, validated order.

    Example:
        Signal(
            side=Side.LONG,
            symbol="MNG",
            entry_price=3.500,
            stop_loss=3.470,
            take_profit=3.560,
            reason="ORB breakout above 3.500",
            timeframe="5m",
            strategy="OpeningRangeBreakout",
        )
    """

    side: Side
    symbol: str
    entry_price: float
    stop_loss: float
    take_profit: float
    reason: str
    timeframe: str
    strategy: str
    timestamp: datetime = field(default_factory=datetime.utcnow)

    @property
    def risk_per_unit(self) -> float:
        return abs(self.entry_price - self.stop_loss)

    @property
    def reward_per_unit(self) -> float:
        return abs(self.take_profit - self.entry_price)

    @property
    def rr_ratio(self) -> float:
        if self.risk_per_unit == 0:
            return 0.0
        return self.reward_per_unit / self.risk_per_unit


class BaseStrategy(ABC):
    """Abstract base for all LunarTrader strategies.

    Subclasses must be pure w.r.t. external state — no I/O, no broker calls.
    The same instance runs in backtest (bar replay) and live (streaming bars).

    Example subclass contract:
        class MyStrategy(BaseStrategy):
            def warmup_bars(self) -> int: return 30
            def on_bar(self, bars: pd.DataFrame) -> Signal | None: ...
            def on_position_update(self, position) -> Signal | None: ...
    """

    def __init__(self, symbol: str, params: dict | None = None) -> None:
        self.symbol = symbol
        self.params = params or {}

    @abstractmethod
    def warmup_bars(self) -> int:
        """Minimum number of historical bars needed before the strategy can produce signals."""

    @abstractmethod
    def on_bar(self, bars: pd.DataFrame) -> Signal | None:
        """Called once per new closed bar.

        Args:
            bars: Rolling OHLCV DataFrame (columns: open, high, low, close, volume).
                  Index is DatetimeIndex. Latest bar is bars.iloc[-1].

        Returns:
            Signal if the strategy wants to act, None otherwise.
        """

    @abstractmethod
    def on_position_update(self, position) -> Signal | None:
        """Called when an open position's state changes (fill, partial, P&L update).

        Used for trailing stops, time-based exits, end-of-day flattening.

        Returns:
            Signal(side=Side.FLAT, ...) to close, None to hold.
        """

    def reset(self) -> None:
        """Reset intraday / per-session state. Called at session open."""
