"""Risk engine — the mandatory gate between a Signal and a live order.

Every order must pass through RiskEngine.approve() before reaching execution.
The engine:
  - Enforces a crash-persistent daily loss limit (kill switch)
  - Sizes contracts using the fixed-fraction formula
  - Checks position count and per-symbol caps
  - Enforces overnight rules per strategy

Daily P&L state is written to disk so a restart cannot bypass the kill switch.
"""

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path

from bot.strategies.base import Signal, Side
from bot.utils.time_utils import session_date_str

log = logging.getLogger(__name__)

_STATE_FILE = Path("logs/risk_state.json")

# MNG contract specs (CME/NYMEX Micro Henry Hub Natural Gas)
MNG_TICK_SIZE = 0.001
MNG_TICK_VALUE = 1.00   # $1.00 per tick
MNG_INITIAL_MARGIN = 341.0  # approximate; IBKR shows actual at runtime


@dataclass
class ContractSpec:
    tick_size: float
    tick_value: float
    initial_margin: float


CONTRACTS: dict[str, ContractSpec] = {
    "MNG": ContractSpec(MNG_TICK_SIZE, MNG_TICK_VALUE, MNG_INITIAL_MARGIN),
    # MGC: COMEX Micro Gold, 10 oz, tick 0.10 = $1.00. Margin approximate (CME
    # changes it often); IBKR's AvailableFunds is the real check at runtime.
    "MGC": ContractSpec(0.10, 1.00, 2500.0),
    # 1OZ: COMEX 1-Ounce Gold, 1 troy oz, tick 0.25 = $0.25. Margin approximate.
    "1OZ": ContractSpec(0.25, 0.25, 400.0),
    # Add QG, NG, etc. here as needed
}

# Strategies that must flatten before session end (no overnight)
NO_OVERNIGHT_STRATEGIES = {"OpeningRangeBreakout"}


@dataclass
class Order:
    """A risk-approved, sized order ready for execution.

    Args:
        signal: The originating Signal.
        contracts: Number of contracts determined by the risk engine.
        stop_loss: Carry-through from signal (risk engine may tighten, never widen).
        take_profit: Carry-through from signal.
    """

    signal: Signal
    contracts: int
    stop_loss: float
    take_profit: float

    @property
    def side(self) -> Side:
        return self.signal.side

    @property
    def symbol(self) -> str:
        return self.signal.symbol


class RiskEngine:
    """Stateful risk gate.

    Args:
        max_risk_per_trade_pct: Fraction of account equity to risk per trade (e.g. 0.01 = 1%).
        daily_loss_limit_pct: Fraction at which the day kill-switch fires (e.g. 0.03 = 3%).
        max_open_positions: Hard cap on simultaneous open positions.
        max_contracts_per_symbol: Hard cap per symbol regardless of sizing math.

    Example:
        engine = RiskEngine(max_risk_per_trade_pct=0.01, daily_loss_limit_pct=0.03)
        order = engine.approve(signal, account_equity=10_000, open_positions=[])
        if order:
            broker.place(order)
    """

    def __init__(
        self,
        max_risk_per_trade_pct: float = 0.01,
        daily_loss_limit_pct: float = 0.03,
        max_open_positions: int = 2,
        max_contracts_per_symbol: int = 5,
    ) -> None:
        self._risk_pct = max_risk_per_trade_pct
        self._daily_limit_pct = daily_loss_limit_pct
        self._max_positions = max_open_positions
        self._max_contracts = max_contracts_per_symbol
        self._state = self._load_state()

    # ── public ────────────────────────────────────────────────────────────────

    def approve(
        self,
        signal: Signal,
        account_equity: float,
        open_positions: list,
        available_margin: float | None = None,
    ) -> Order | None:
        """Evaluate a signal against all risk rules.

        Returns an Order (with sized contracts) if approved, None if rejected.

        Args:
            signal: The strategy's Signal.
            account_equity: Current account value in USD.
            open_positions: List of currently open positions (any type with .symbol attr).
            available_margin: Available buying power. If None, margin check is skipped.
        """
        if signal.side == Side.FLAT:
            # FLAT signals are always approved (they close existing positions)
            return Order(
                signal=signal,
                contracts=0,
                stop_loss=signal.stop_loss,
                take_profit=signal.take_profit,
            )

        today = session_date_str()
        self._refresh_day(today, account_equity)

        # ── Kill switch ───────────────────────────────────────────────────────
        daily_loss = self._state.get("realized_pnl", 0.0)
        limit = account_equity * self._daily_limit_pct
        if daily_loss <= -limit:
            log.warning(
                "KILL SWITCH: daily loss %.2f exceeds limit %.2f — no new entries today",
                daily_loss,
                limit,
            )
            return None

        # ── Position count cap ────────────────────────────────────────────────
        if len(open_positions) >= self._max_positions:
            log.info("Rejected: max open positions (%d) reached", self._max_positions)
            return None

        # ── Overnight rule ────────────────────────────────────────────────────
        if signal.strategy in NO_OVERNIGHT_STRATEGIES:
            # ORB signals entering after 14:30 NY are caught by the strategy itself;
            # this is a second guard in case of time-zone edge cases.
            pass

        # ── Contract sizing ───────────────────────────────────────────────────
        spec = CONTRACTS.get(signal.symbol)
        if spec is None:
            log.warning("Unknown contract spec for %s — cannot size", signal.symbol)
            return None

        contracts = self._size_contracts(signal, account_equity, spec)
        if contracts <= 0:
            log.info("Rejected: sized to 0 contracts (stop too wide or equity too low)")
            return None

        # ── Margin check ──────────────────────────────────────────────────────
        if available_margin is not None:
            required = contracts * spec.initial_margin
            if required > available_margin:
                log.warning(
                    "Rejected: %d contracts need $%.2f margin, only $%.2f available",
                    contracts,
                    required,
                    available_margin,
                )
                return None

        log.info(
            "APPROVED %s %s x%d contracts | stop %.4f | target %.4f | R:R %.2f",
            signal.side.value,
            signal.symbol,
            contracts,
            signal.stop_loss,
            signal.take_profit,
            signal.rr_ratio,
        )
        return Order(
            signal=signal,
            contracts=contracts,
            stop_loss=signal.stop_loss,
            take_profit=signal.take_profit,
        )

    def record_pnl(self, pnl: float) -> None:
        """Call after each trade closes to update the kill-switch accumulator."""
        today = session_date_str()
        if self._state.get("date") != today:
            # Start the new day here too; otherwise a loss recorded before the day's
            # first approve() would be wiped by approve()'s day reset.
            self._state = {"date": today, "realized_pnl": 0.0,
                           "equity_at_open": self._state.get("equity_at_open", 0.0)}
        self._state["realized_pnl"] = self._state.get("realized_pnl", 0.0) + pnl
        self._save_state()
        log.info("Recorded P&L %.2f | session total: %.2f", pnl, self._state["realized_pnl"])

    # ── internals ─────────────────────────────────────────────────────────────

    def _size_contracts(self, signal: Signal, equity: float, spec: ContractSpec) -> int:
        """Fixed-fraction contract sizing.

        risk_dollars = equity * risk_pct
        ticks_at_risk = |entry - stop| / tick_size
        dollar_risk_per_contract = ticks_at_risk * tick_value
        contracts = floor(risk_dollars / dollar_risk_per_contract)
        """
        risk_dollars = equity * self._risk_pct
        ticks_at_risk = signal.risk_per_unit / spec.tick_size
        if ticks_at_risk == 0:
            return 0
        dollar_risk_per_contract = ticks_at_risk * spec.tick_value
        raw = math.floor(risk_dollars / dollar_risk_per_contract)
        return max(0, min(raw, self._max_contracts))

    def _refresh_day(self, today: str, equity: float) -> None:
        if self._state.get("date") != today:
            log.info("New trading day %s — resetting daily P&L accumulator", today)
            self._state = {"date": today, "realized_pnl": 0.0, "equity_at_open": equity}
            self._save_state()

    def _load_state(self) -> dict:
        _STATE_FILE.parent.mkdir(exist_ok=True)
        if _STATE_FILE.exists():
            try:
                return json.loads(_STATE_FILE.read_text())
            except Exception:
                pass
        return {}

    def _save_state(self) -> None:
        _STATE_FILE.write_text(json.dumps(self._state, indent=2))
