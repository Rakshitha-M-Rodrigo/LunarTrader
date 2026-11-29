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
import copy
import logging
import time
from datetime import date
from dataclasses import dataclass

import pandas as pd
from ib_async import IB, Future, LimitOrder, MarketOrder, StopLimitOrder, StopOrder, Order as IBOrder, util
from ib_async.util import UNSET_DOUBLE

from bot.execution.contracts import (
    is_stock, stock_contract,
    EXCHANGES, ContractInfo, continuous, list_contract_infos, needs_roll, resolve_tradeable,
)
from bot.risk.engine import CONTRACTS, Order
from bot.strategies.base import Side

log = logging.getLogger(__name__)

MAX_SPREAD_TICKS = 6     # wider bid/ask = quote too thin to price a basis from
CONTRACT_TTL = 6 * 3600  # seconds before re-resolving the tradeable month
# IBKR informational codes that may appear on a successful modification
INFO_CODES = {399, 2109, 10349}
# 2109 = "outsideRth ignored": harmless for futures, but for a stock stop it means the
# stop will NOT work pre/post-market, so it is a failure there.
STOCK_FATAL_CODES = {2109}
STOCK_STOP_LIMIT_OFFSET = 0.01   # stop-limit limit price 1% beyond the trigger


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
        self._contracts: dict = {}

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

    async def place_bracket(self, order: Order, entry_type: str = "limit") -> list[Fill]:
        """Place a bracket order (entry + stop + take-profit atomically).

        Args:
            order: A risk-engine approved Order.
            entry_type: "limit" (default, entry at signal price) or "market"
                (swing strategies validated on next-bar-open market fills).

        Returns:
            List of Fill objects (one per leg that fills, typically one for entry).
        """
        contract = await self._qualify_contract(order.symbol)
        action = "BUY" if order.side == Side.LONG else "SELL"
        reverse_action = "SELL" if order.side == Side.LONG else "BUY"

        if is_stock(order.symbol):
            # IBKR rejects market orders outside regular hours, and the owner trades
            # pre/post-market: marketable limit entry, all legs outsideRth.
            parent = await self._stock_bracket(action, reverse_action, order)
        elif entry_type == "market":
            parent = self._market_bracket(action, reverse_action, order)
        else:
            # Entry — limit at signal price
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
            filled = int(t.orderStatus.filled or 0)
            if filled > 0:
                # orderStatus carries cumulative qty / average price across partial fills
                result.append(Fill(
                    order_id=t.order.orderId,
                    symbol=order.symbol,
                    side=t.order.action,
                    contracts=filled,
                    avg_fill_price=float(t.orderStatus.avgFillPrice),
                    commission=sum(f.commissionReport.commission for f in t.fills
                                   if f.commissionReport and f.commissionReport.commission),
                ))
        return result

    async def _stock_bracket(self, action: str, reverse_action: str, order: Order,
                             max_slip: float = 0.002) -> list:
        """Marketable-limit parent (bid/ask +/- 0.2%) + LMT target + STP stop, all
        outsideRth=True so they work 04:00-20:00 ET. The stop must be verified on
        paper outside RTH: IBKR simulates stop triggers for US stocks there.
        """
        qty = order.contracts
        ref = None
        try:
            c = await self._qualify_contract(order.symbol)
            [tk] = await self._ib.reqTickersAsync(c)
            ref = tk.ask if action == "BUY" else tk.bid
            ref = ref if ref and ref == ref and ref > 0 else None
        except Exception:
            ref = None
        ref = ref or order.signal.entry_price
        lmt = round(ref * (1 + max_slip) if action == "BUY" else ref * (1 - max_slip), 2)
        pid = self._ib.client.getReqId()
        parent = LimitOrder(action, qty, lmt, orderId=pid, transmit=False, tif="DAY", outsideRth=True)
        tp = LimitOrder(reverse_action, qty, round(order.take_profit, 2), orderId=self._ib.client.getReqId(),
                        parentId=pid, transmit=False, tif="GTC", outsideRth=True)
        # IBKR only triggers stock stops outside RTH as STOP LIMIT (plain STP gets 2109).
        sl = StopLimitOrder(reverse_action, qty, self._stop_limit(order.stop_loss, reverse_action),
                            round(order.stop_loss, 2), orderId=self._ib.client.getReqId(),
                            parentId=pid, transmit=True, tif="GTC", outsideRth=True)
        return [parent, tp, sl]

    @staticmethod
    def _stop_limit(stop: float, action: str) -> float:
        """Limit price for a stock stop-limit: 1% beyond the trigger (worse side)."""
        off = STOCK_STOP_LIMIT_OFFSET
        return round(stop * (1 - off) if action == "SELL" else stop * (1 + off), 2)

    def _market_bracket(self, action: str, reverse_action: str, order: Order) -> list:
        """Market parent + limit take-profit + stop-loss, transmitted as one group."""
        qty = order.contracts
        pid = self._ib.client.getReqId()
        parent = MarketOrder(action, qty, orderId=pid, transmit=False)
        tp = LimitOrder(reverse_action, qty, round(order.take_profit, 4),
                        orderId=self._ib.client.getReqId(), parentId=pid,
                        transmit=False, tif="GTC")
        sl = StopOrder(reverse_action, qty, round(order.stop_loss, 4),
                       orderId=self._ib.client.getReqId(), parentId=pid,
                       transmit=True, tif="GTC")
        return [parent, tp, sl]

    def is_connected(self) -> bool:
        return self._ib.isConnected()

    async def refresh_positions(self) -> None:
        """Re-request positions from IBKR. The local cache is emptied on disconnect,
        so a stale 0 must never be read as "flat".

        Raises:
            ConnectionError if not connected.
        """
        if not self._ib.isConnected():
            raise ConnectionError("IBKR not connected")
        await self._ib.reqPositionsAsync()

    async def position_qty(self, symbol: str) -> int:
        """Signed position size for `symbol` (long > 0, short < 0, flat 0), freshly requested.

        Raises:
            ConnectionError if not connected.
        """
        await self.refresh_positions()
        return int(sum(p.position for p in self._ib.positions() if p.contract.symbol == symbol))

    async def modify_stop(self, symbol: str, new_stop: float) -> bool:
        """Move the working stop order(s) for `symbol` to `new_stop`.

        Returns:
            True if at least one working stop order was modified.

        Example:
            await broker.modify_stop("MGC", 3612.4)
        """
        stops = self._working(symbol, "STP LMT" if is_stock(symbol) else "STP")
        if not stops:
            log.warning("modify_stop: no working stop order found for %s", symbol)
            return False
        ok = True
        for t in stops:
            stock = is_stock(symbol)
            new = round(new_stop, 2 if stock else 4)
            o = copy.copy(t.order)           # never mutate the cached broker view
            o.auxPrice = new
            if stock:                         # keep the stop-limit's limit 1% beyond the trigger
                o.lmtPrice = self._stop_limit(new, o.action)
            o.transmit = True
            acked = await self._send_and_confirm(
                t, o, lambda t=t: abs(t.order.auxPrice - new) < 1e-9,
                fatal=STOCK_FATAL_CODES if stock else frozenset())
            log.info("Stop for %s -> %.4f (orderId=%s) %s", symbol, new, t.order.orderId,
                     "accepted" if acked else "NOT CONFIRMED")
            ok = ok and acked
        return ok

    def _working(self, symbol: str, order_type: str | None = None) -> list:
        return [t for t in self._ib.openTrades()
                if t.contract.symbol == symbol and not t.isDone()
                and (order_type is None or t.order.orderType == order_type)]

    async def _send_and_confirm(self, trade, order, confirmed, timeout: float = 5.0,
                                fatal: frozenset | set = frozenset()) -> bool:
        """Send a modification and wait for IBKR's echo.

        ib_async appends a local "Modify" log entry on send, so log growth alone
        proves nothing. Success = `confirmed()` becomes true, which happens when
        IBKR's openOrder echo copies the broker-side values onto trade.order
        (or the order fills). Failure = an error code logged after the send,
        the order ending unfilled, or timeout.
        """
        n_log = len(trade.log)                      # local "Modify" entries carry errorCode 0
        self._ib.placeOrder(trade.contract, order)
        deadline = asyncio.get_event_loop().time() + timeout
        while asyncio.get_event_loop().time() < deadline:
            if confirmed():
                return True
            if any(e.errorCode and (e.errorCode not in INFO_CODES or e.errorCode in fatal)
                   for e in trade.log[n_log:]):
                return False
            if trade.isDone() and trade.orderStatus.status != "Filled":
                return False
            await asyncio.sleep(0.2)
        return False

    async def last_fill_price(self, symbol: str) -> float | None:
        """Price of the most recent execution for `symbol` this session, if any."""
        fills = [f for f in self._ib.fills() if f.contract.symbol == symbol]
        if not fills:
            return None
        return float(max(fills, key=lambda f: f.time).execution.avgPrice)

    async def cancel_symbol_orders(self, symbol: str, wait: float = 0.0) -> int | bool:
        """Cancel this client's working orders for `symbol` only.

        Unlike cancel_all() (reqGlobalCancel), this never touches other
        symbols' protective stops — e.g. the swing runner's MGC stop.

        Args:
            wait: 0 = fire and return the count; > 0 = wait up to `wait` seconds
                  and return True only if every cancel is confirmed done.
        """
        working = self._working(symbol)
        for t in working:
            self._ib.cancelOrder(t.order)
        if working:
            log.info("Cancelling %d working order(s) for %s", len(working), symbol)
        if not wait:
            return len(working)
        return await self._wait(lambda: all(t.isDone() for t in working), wait)

    async def cancel_entry(self, symbol: str, wait: float = 10.0) -> str:
        """Cancel an unfilled bracket parent (IBKR cancels its children with it).

        Returns:
            "cancelled", "filled" (parent filled before the cancel landed —
            its children keep protecting it), "none" (no working parent), or "unknown".
        """
        parents = [t for t in self._working(symbol) if not t.order.parentId
                   and t.order.orderType in ("MKT", "LMT")]
        if not parents:
            return "none"
        for t in parents:
            self._ib.cancelOrder(t.order)
        if not await self._wait(lambda: all(t.isDone() for t in parents), wait):
            return "unknown"
        return "filled" if any(t.orderStatus.status == "Filled" for t in parents) else "cancelled"

    async def executions_today(self, symbol: str) -> list[tuple[str, int, float, str, float]]:
        """(side BUY/SELL, qty, price, iso time, commission) of today's executions for `symbol`.

        IBKR only returns the current day's executions. Corrections reuse the
        execId base with a new suffix; only the latest version is kept.
        """
        fills = await self._ib.reqExecutionsAsync()
        latest: dict[str, object] = {}
        for f in fills:
            if f.contract.symbol != symbol:
                continue
            base = f.execution.execId.rsplit(".", 1)[0]
            prev = latest.get(base)
            if prev is None or f.execution.execId > prev.execution.execId:
                latest[base] = f
        out = []
        for f in latest.values():
            side = "BUY" if f.execution.side in ("BOT", "BUY") else "SELL"
            comm = f.commissionReport.commission if f.commissionReport and f.commissionReport.commission else 0.0
            out.append((side, int(f.execution.shares), float(f.execution.price), f.time.isoformat(), float(comm)))
        return sorted(out, key=lambda x: x[3])

    async def close_position(self, symbol: str, timeout: float = 30.0) -> float | None:
        if is_stock(symbol):
            # Swing runner never calls this for stocks (no rolls). Market orders are
            # rejected outside RTH, so refuse rather than half-close.
            log.error("close_position(%s): not supported for stocks — close in TWS", symbol)
            return None
        return await self._close_future(symbol, timeout)

    async def _close_future(self, symbol: str, timeout: float = 30.0) -> float | None:
        """Flatten `symbol` without ever leaving it unprotected.

        If a working bracket stop exists, it is converted in place to a market
        order: same order, same quantity, and IBKR's bracket cancels the target.
        There is no cancel-then-resend window in which the stop could also fill
        (flipping the position) or the close could fail with no stop left.
        Only when no stop exists are the symbol's orders cancelled (and confirmed
        cancelled) before a fresh market order is sized from re-requested positions.

        Returns:
            Average exit price, or None if nothing was closed or the fill was not
            confirmed within `timeout` (caller must alert; any stop is untouched
            unless it was the order converted to market).

        Example:
            px = await broker.close_position("MNG")
        """
        trades = []
        for t in self._working(symbol, "STP"):
            o = copy.copy(t.order)
            o.orderType = "MKT"
            o.auxPrice = UNSET_DOUBLE
            o.transmit = True
            if await self._send_and_confirm(
                    t, o, lambda t=t: t.order.orderType == "MKT" or t.orderStatus.status == "Filled"):
                log.info("Flattening %s: stop orderId=%s converted to market", symbol, t.order.orderId)
                trades.append(t)
            else:
                log.warning("%s: IBKR did not accept STP->MKT for orderId=%s; stop still working",
                            symbol, t.order.orderId)
        if not trades:
            # Fallback: cancel everything for the symbol, confirm, re-read positions, then close.
            # If a stop fills during the cancel, the refreshed position is 0 and nothing is sent.
            if not await self.cancel_symbol_orders(symbol, wait=min(10.0, timeout)):
                log.error("close_position(%s): cancels not confirmed; not sending a close", symbol)
                return None
            await self.refresh_positions()
            for p in self._ib.positions():
                if p.contract.symbol != symbol or p.position == 0:
                    continue
                c = p.contract
                c.exchange = EXCHANGES.get(symbol, c.exchange)
                action = "SELL" if p.position > 0 else "BUY"
                trades.append(self._ib.placeOrder(c, MarketOrder(action, abs(p.position))))
                log.info("Flattening %s: %s %d (market)", symbol, action, abs(p.position))
            if not trades:
                return None
        await self._wait(lambda: all(t.isDone() for t in trades), timeout)
        if not all(t.orderStatus.status == "Filled" for t in trades):
            log.error("close_position(%s): fill not confirmed", symbol)
            return None
        qty = sum(t.orderStatus.filled for t in trades)
        return float(sum(t.orderStatus.avgFillPrice * t.orderStatus.filled for t in trades) / qty)

    async def _wait(self, cond, timeout: float) -> bool:
        deadline = asyncio.get_event_loop().time() + timeout
        while not cond():
            if asyncio.get_event_loop().time() >= deadline:
                return False
            await asyncio.sleep(0.2)
        return True

    async def held_contract(self, symbol: str) -> ContractInfo | None:
        """ContractInfo of the month currently held for `symbol` (None if flat)."""
        held = [p.contract for p in self._ib.positions() if p.contract.symbol == symbol and p.position]
        if not held:
            return None
        infos, _ = await list_contract_infos(self._ib, symbol)
        by_id = {i.con_id: i for i in infos}
        c = held[0]
        return by_id.get(c.conId) or ContractInfo(c.conId, c.lastTradeDateOrContractMonth,
                                                   c.lastTradeDateOrContractMonth[:6])

    async def roll_target(self, symbol: str) -> ContractInfo | None:
        """Contract to roll the held position into today, or None if no roll is due."""
        if is_stock(symbol):
            return None   # stocks never expire
        held = await self.held_contract(symbol)
        if held is None:
            return None
        infos, _ = await list_contract_infos(self._ib, symbol)
        return needs_roll(symbol, held, infos, date.today())

    def refresh_contract(self, symbol: str) -> None:
        """Drop the cached tradeable month so the next call re-resolves it."""
        self._contracts.pop(symbol, None)

    async def quote(self, symbol: str) -> float | None:
        """Last (or bid/ask mid) price of the current tradeable month."""
        c = await self._qualify_contract(symbol)
        [tk] = await self._ib.reqTickersAsync(c)
        for px in (tk.last, tk.marketPrice(), (tk.bid + tk.ask) / 2 if tk.bid and tk.ask else None):
            if px is not None and px == px and px > 0:
                return float(px)
        return None

    async def basis(self, symbol: str, held: bool = False) -> float | None:
        """Price of a specific month minus the continuous-future price (stocks: 0.0).

        Args:
            held: True = the month currently held (for trailing an open position);
                  False = the month new entries would trade.

        Returns:
            0.0 when IBKR's continuous contract already points at that month
            (no quotes needed). None when the months differ and a quote is
            missing (caller must not act on unconverted levels).
        """
        if is_stock(symbol):
            return 0.0
        trade_c = await self._qualify_contract(symbol)
        if held:
            hc = next((p.contract for p in self._ib.positions()
                       if p.contract.symbol == symbol and p.position), None)
            if hc is not None:
                trade_c = Future(conId=hc.conId, exchange=EXCHANGES[symbol])
                await self._ib.qualifyContractsAsync(trade_c)
        cf = continuous(symbol)
        await self._ib.qualifyContractsAsync(cf)
        if cf.conId == trade_c.conId:
            return 0.0
        tks = await self._ib.reqTickersAsync(trade_c, Future(conId=cf.conId, exchange=EXCHANGES[symbol]))
        pxs = [self._fair_price(tk, s) for tk, s in zip(tks, (symbol, symbol))]
        if len(pxs) != 2 or any(p is None or p != p or p <= 0 for p in pxs):
            log.warning("basis(%s): months differ and a quote is missing", symbol)
            return None
        return float(pxs[0] - pxs[1])

    async def cross_basis(self, symbol: str, signal_symbol: str, held: bool = False) -> float | None:
        """Price of `symbol`'s month (held or tradeable) minus `signal_symbol`'s continuous price.

        Used when signals come from another contract's chart (1OZ traded from MGC
        bars): add the result to chart levels to get tradeable-contract levels.
        None when either quote is missing.

        Example:
            b = await broker.cross_basis("1OZ", "MGC")   # e.g. +4.3
        """
        trade_c = await self._qualify_contract(symbol)
        if held:
            hc = next((p.contract for p in self._ib.positions()
                       if p.contract.symbol == symbol and p.position), None)
            if hc is not None:
                trade_c = Future(conId=hc.conId, exchange=EXCHANGES[symbol])
                await self._ib.qualifyContractsAsync(trade_c)
        cf = continuous(signal_symbol)
        await self._ib.qualifyContractsAsync(cf)
        tks = await self._ib.reqTickersAsync(trade_c, Future(conId=cf.conId, exchange=EXCHANGES[signal_symbol]))
        pxs = [self._fair_price(tk, s) for tk, s in zip(tks, (symbol, signal_symbol))]
        if len(pxs) != 2 or any(p is None or p != p or p <= 0 for p in pxs):
            log.warning("cross_basis(%s<-%s): quote missing", symbol, signal_symbol)
            return None
        return float(pxs[0] - pxs[1])

    @staticmethod
    def _fair_price(tk, symbol: str) -> float | None:
        """Bid/ask midpoint; None if either side is missing or the spread is too wide.

        Thin contracts (1OZ, MNG) often have a stale last trade inside a wide
        spread; marketPrice() would return it, so a basis is never built from it.
        """
        bid, ask = tk.bid, tk.ask
        if not (bid and ask and bid == bid and ask == ask and 0 < bid <= ask):
            return None
        tick = CONTRACTS[symbol].tick_size if symbol in CONTRACTS else 0.0
        if tick and (ask - bid) > MAX_SPREAD_TICKS * tick + 1e-12:
            return None
        return float((bid + ask) / 2)

    async def history_1h(self, symbol: str, duration: str = "1 Y") -> pd.DataFrame:
        """1-hour bars incl. overnight (useRTH=False), UTC index of bar starts.

        Example:
            df = await broker.history_1h("MGC", "1 Y")
        """
        contract = stock_contract(symbol) if is_stock(symbol) else continuous(symbol)
        await self._ib.qualifyContractsAsync(contract)
        # CONTFUT history spans rolls; endDateTime must be "" for continuous futures.
        # Stocks: useRTH=False includes pre/post-market bars, as in research.
        raw = await self._ib.reqHistoricalDataAsync(
            contract, endDateTime="", durationStr=duration, barSizeSetting="1 hour",
            whatToShow="TRADES", useRTH=False, formatDate=2,
        )
        if not raw:
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        df = util.df(raw)[["date", "open", "high", "low", "close", "volume"]]
        df = df.set_index(pd.to_datetime(df["date"], utc=True)).drop(columns="date")
        return df.sort_index()

    async def cancel_all(self) -> None:
        """Cancel ALL open orders account-wide (reqGlobalCancel) — emergency use only.

        This also cancels other processes' protective stops. Prefer
        cancel_symbol_orders() / close_position() in strategy flows.
        """
        self._ib.reqGlobalCancel()
        log.warning("Cancelled all open orders (reqGlobalCancel).")

    # ── internals ─────────────────────────────────────────────────────────────

    async def _qualify_contract(self, symbol: str):
        """Tradeable outright month per bot.execution.contracts roll rules.

        Cached for CONTRACT_TTL so a long-running process picks up the next
        month after a roll date without a restart.
        """
        if is_stock(symbol):
            if symbol not in self._contracts:
                c = stock_contract(symbol)
                await self._ib.qualifyContractsAsync(c)
                self._contracts[symbol] = (c, float("inf"))
            return self._contracts[symbol][0]
        if symbol not in EXCHANGES:
            raise ValueError(f"No contract mapping for: {symbol}")
        cached = self._contracts.get(symbol)
        now = time.monotonic()
        if cached and now - cached[1] < CONTRACT_TTL:
            return cached[0]
        c = await resolve_tradeable(self._ib, symbol)
        log.info("%s resolved to %s (conId=%s)", symbol, c.localSymbol, c.conId)
        self._contracts[symbol] = (c, now)
        return c
