"""IBKR broker adapter — places bracket orders via ib_async.

Targets IB Gateway paper port (4002) by default.
Switch to port 4001 for live trading after paper runs are validated.

Always uses bracket orders (entry + stop + take-profit atomically) so a
crash cannot leave an unprotected position in the market.

Example:
    broker = IBKRBroker(host="127.0.0.1", port=4002, client_id=1)
    await broker.connect()
    trade = await broker.place_bracket(order)
    await broker.disconnect()
"""

import asyncio
import logging
from dataclasses import dataclass

from ib_async import IB, Future, LimitOrder, StopOrder, Order as IBOrder, util

from bot.risk.engine import Order
from bot.strategies.base import Side

log = logging.getLogger(__name__)


@dataclass
class Fill:
    order_id: int
    symbol: str
    side: str
    contracts: int
    avg_fill_price: float
    commission: float


class IBKRBroker:
    """Thin async wrapper around ib_async for order placement.

    Args:
        host: IB Gateway / TWS host.
        port: 4002 = Gateway paper, 4001 = Gateway live, 7497 = TWS paper.
        client_id: Must be unique per running process (IBKR constraint).

    Example:
        broker = IBKRBroker(port=4002, client_id=1)
        await broker.connect()
        fill = await broker.place_bracket(order)
        await broker.disconnect()
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 4002, client_id: int = 1) -> None:
        self._host = host
        self._port = port
        self._client_id = client_id
        self._ib = IB()

    async def connect(self) -> None:
        log.info("Connecting to IB Gateway %s:%d (clientId=%d)…", self._host, self._port, self._client_id)
        await self._ib.connectAsync(self._host, self._port, clientId=self._client_id)
        log.info("Connected. Account: %s", self._ib.managedAccounts())

    async def disconnect(self) -> None:
        self._ib.disconnect()
        log.info("Disconnected from IB Gateway.")

    async def account_equity(self) -> float:
        """Return net liquidation value of the account."""
        values = self._ib.accountValues()
        for v in values:
            if v.tag == "NetLiquidation" and v.currency == "USD":
                return float(v.value)
        return 0.0

    async def available_margin(self) -> float:
        """Return available funds (buying power) for new positions."""
        values = self._ib.accountValues()
        for v in values:
            if v.tag == "AvailableFunds" and v.currency == "USD":
                return float(v.value)
        return 0.0

    async def open_positions(self) -> list:
        """Return list of current open positions."""
        return list(self._ib.positions())

    async def place_bracket(self, order: Order) -> list[Fill]:
        """Place a bracket order (entry + stop + take-profit atomically).

        Args:
            order: A risk-engine approved Order.

        Returns:
            List of Fill objects (one per leg that fills, typically one for entry).
        """
        contract = await self._qualify_contract(order.symbol)
        action = "BUY" if order.side == Side.LONG else "SELL"
        reverse_action = "SELL" if order.side == Side.LONG else "BUY"

        # Entry — limit at signal price (use market if slippage is acceptable)
        parent = self._ib.bracketOrder(
            action=action,
            quantity=order.contracts,
            limitPrice=round(order.signal.entry_price, 4),
            takeProfitPrice=round(order.take_profit, 4),
            stopLossPrice=round(order.stop_loss, 4),
        )

        fills = []
        for leg in parent:
            trade = self._ib.placeOrder(contract, leg)
            log.info(
                "Placed %s %s x%d @ %.4f (orderId=%s)",
                leg.action, order.symbol, leg.totalQuantity,
                getattr(leg, "lmtPrice", getattr(leg, "auxPrice", 0)),
                leg.orderId,
            )
            fills.append(trade)

        # Wait for parent leg (entry) fill with a 30-second timeout
        entry_trade = fills[0]
        deadline = asyncio.get_event_loop().time() + 30
        while not entry_trade.isDone() and asyncio.get_event_loop().time() < deadline:
            await asyncio.sleep(0.2)

        result = []
        for t in fills:
            if t.fills:
                f = t.fills[-1]
                result.append(Fill(
                    order_id=t.order.orderId,
                    symbol=order.symbol,
                    side=t.order.action,
                    contracts=int(f.execution.shares),
                    avg_fill_price=f.execution.avgPrice,
                    commission=f.commissionReport.commission if f.commissionReport else 0.0,
                ))
        return result

    async def cancel_all(self) -> None:
        """Cancel all open orders — emergency use."""
        self._ib.reqGlobalCancel()
        log.warning("Cancelled all open orders (reqGlobalCancel).")

    # ── internals ─────────────────────────────────────────────────────────────

    async def _qualify_contract(self, symbol: str):
        # CONTRACT ROLL: before qualifying, check whether the front-month contract
        # is within the roll window (default: 5 days before expiry).
        # Use bot.utils.contract_roll.should_roll(contract_month) and advance to
        # next_contract_month() if True.  The contract_month must be tracked in
        # config or derived from IBKR's returned contract details.
        # See bot/utils/contract_roll.py for the full utility.
        if symbol == "MNG":
            c = Future(symbol="MNG", exchange="NYMEX", currency="USD")
        else:
            raise ValueError(f"No contract mapping for: {symbol}")
        await self._ib.qualifyContractsAsync(c)
        return c
