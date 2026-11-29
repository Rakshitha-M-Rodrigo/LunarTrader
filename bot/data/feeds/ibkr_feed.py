"""Live bar feed from IBKR via ib_async real-time data.

Streams 5-second real-time bars from IBKR and aggregates them into
configurable-resolution OHLCV DataFrames. Calls a registered callback
once per completed bar.

Example:
    feed = IBKRFeed(host="127.0.0.1", port=4002, client_id=2)

    async def on_bar(symbol: str, bars: pd.DataFrame):
        signal = strategy.on_bar(bars)
        ...

    await feed.subscribe("MNG", bar_minutes=5, callback=on_bar)
    await feed.run_forever()
"""

import asyncio
import logging
from collections import defaultdict
from datetime import datetime, timezone
from typing import Awaitable, Callable

import pandas as pd
from ib_async import IB, Future, RealTimeBarList, util

from bot.execution.contracts import resolve_tradeable

log = logging.getLogger(__name__)

BarCallback = Callable[[str, pd.DataFrame], Awaitable[None]]


class IBKRFeed:
    """Async live bar feed aggregated from IBKR 5-second real-time bars.

    Args:
        host: IB Gateway host.
        port: IB Gateway port (paper = 4002).
        client_id: Unique per process — use a different ID than the broker adapter.
        history_bars: How many historical bars to prepend on startup for strategy warm-up.

    Example:
        feed = IBKRFeed(port=4002, client_id=2)
        await feed.subscribe("MNG", bar_minutes=5, callback=my_async_handler)
        await feed.run_forever()
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 4002,
        client_id: int = 2,
        history_bars: int = 200,
    ) -> None:
        self._host = host
        self._port = port
        self._client_id = client_id
        self._history_bars = history_bars
        self._ib = IB()
        self._subscriptions: dict[str, dict] = {}  # symbol → {bar_minutes, callback, buffer, bars_df}
        self._rt_bars: dict[str, RealTimeBarList] = {}

    async def subscribe(
        self,
        symbol: str,
        bar_minutes: int,
        callback: BarCallback,
    ) -> None:
        """Register a live bar subscription for `symbol`.

        Args:
            symbol: e.g. "MNG".
            bar_minutes: Target bar resolution (1, 5, 15, etc.). IBKR provides
                5-second bars; these are aggregated up.
            callback: Async function receiving (symbol, bars_df) on each complete bar.
        """
        self._subscriptions[symbol] = {
            "bar_minutes": bar_minutes,
            "callback": callback,
            "buffer": [],          # accumulates 5-second bars until bar_minutes elapsed
            "bars_df": pd.DataFrame(),
        }
        log.info("Subscribed to %s @ %d-minute bars", symbol, bar_minutes)

    async def run_forever(self) -> None:
        """Connect and stream bars until the process is stopped."""
        await self._connect()
        await self._warm_up_history()
        await self._start_rt_subscriptions()
        log.info("Feed running — streaming live bars…")
        await asyncio.sleep(float("inf"))

    async def stop(self) -> None:
        for sym, rt in self._rt_bars.items():
            self._ib.cancelRealTimeBars(rt)
        self._ib.disconnect()
        log.info("Feed stopped.")

    # ── internals ─────────────────────────────────────────────────────────────

    async def _connect(self) -> None:
        log.info("Feed connecting to %s:%d (clientId=%d)…", self._host, self._port, self._client_id)
        await self._ib.connectAsync(self._host, self._port, clientId=self._client_id)
        log.info("Feed connected.")

    async def _warm_up_history(self) -> None:
        for symbol, sub in self._subscriptions.items():
            bar_minutes = sub["bar_minutes"]
            bar_size = f"{bar_minutes} mins" if bar_minutes > 1 else "1 min"
            bars_needed = self._history_bars
            duration = f"{max(5, bars_needed * bar_minutes // (60 * 6))} D"

            contract = await resolve_tradeable(self._ib, symbol)

            raw = await self._ib.reqHistoricalDataAsync(
                contract,
                endDateTime="",
                durationStr=duration,
                barSizeSetting=bar_size,
                whatToShow="TRADES",
                useRTH=True,
            )
            if raw:
                df = util.df(raw)[["date", "open", "high", "low", "close", "volume"]]
                df = df.rename(columns={"date": "timestamp"}).set_index("timestamp")
                df.index = pd.to_datetime(df.index, utc=True)
                sub["bars_df"] = df.tail(bars_needed)
                log.info("Warmed up %d historical bars for %s", len(sub["bars_df"]), symbol)

    async def _start_rt_subscriptions(self) -> None:
        for symbol, sub in self._subscriptions.items():
            contract = await resolve_tradeable(self._ib, symbol)
            rt = self._ib.reqRealTimeBars(contract, 5, "TRADES", False)
            self._rt_bars[symbol] = rt
            rt.updateEvent += self._make_bar_handler(symbol)
            log.info("Real-time 5s bars started for %s", symbol)

    def _make_bar_handler(self, symbol: str):
        """Return an ib_async event handler that aggregates 5-second bars."""
        sub = self._subscriptions[symbol]
        bars_per_target = sub["bar_minutes"] * 60 // 5

        def handler(bars, hasNewBar):
            if not hasNewBar:
                return
            latest = bars[-1]
            sub["buffer"].append({
                "open": latest.open,
                "high": latest.high,
                "low": latest.low,
                "close": latest.close,
                "volume": latest.volume,
                "time": datetime.fromtimestamp(latest.time, tz=timezone.utc),
            })

            if len(sub["buffer"]) >= bars_per_target:
                buf = sub["buffer"]
                agg = pd.Series({
                    "open": buf[0]["open"],
                    "high": max(b["high"] for b in buf),
                    "low": min(b["low"] for b in buf),
                    "close": buf[-1]["close"],
                    "volume": sum(b["volume"] for b in buf),
                })
                ts = pd.Timestamp(buf[-1]["time"])
                agg.name = ts

                new_row = pd.DataFrame([agg], index=[ts])
                sub["bars_df"] = pd.concat([sub["bars_df"], new_row]).tail(500)
                sub["buffer"] = []

                asyncio.create_task(sub["callback"](symbol, sub["bars_df"].copy()))

        return handler

    @staticmethod
    def _resolve_contract(symbol: str):
        """Unqualified contract template (kept for callers). Live code uses
        bot.execution.contracts.resolve_tradeable, which picks a specific month."""
        # CONTRACT ROLL: before returning the contract, check whether the front-month
        # is within the roll window using bot.utils.contract_roll.should_roll().
        # If True, advance to next_contract_month() before constructing the Future.
        # This applies to both _warm_up_history() and _start_rt_subscriptions()
        # so historical and real-time data always come from the active front-month.
        # See bot/utils/contract_roll.py for the full utility.
        if symbol == "MNG":
            return Future(symbol="MNG", exchange="NYMEX", currency="USD")
        raise ValueError(f"No contract mapping for: {symbol}")
