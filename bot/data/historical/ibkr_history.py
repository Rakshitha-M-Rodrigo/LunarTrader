"""Historical OHLCV data loader via IBKR TWS API (ib_async).

Downloads bars for backtesting and strategy warm-up. Results are cached
to disk so repeated runs don't hammer the IBKR pacing limits.

Example:
    loader = IBKRHistoryLoader(host="127.0.0.1", port=4002, client_id=10)
    bars = await loader.fetch("MNG", "5 mins", "3 M")
    # Returns a pd.DataFrame with DatetimeIndex and columns: open, high, low, close, volume
"""

import asyncio
import logging
import pickle
from datetime import datetime
from pathlib import Path

import pandas as pd
from ib_async import IB, Future, util

from bot.execution.contracts import continuous

log = logging.getLogger(__name__)

_CACHE_DIR = Path("logs/bar_cache")


def _mng_contract() -> Future:
    return Future(symbol="MNG", exchange="NYMEX", currency="USD")


class IBKRHistoryLoader:
    """Fetch and cache historical bars from IBKR via ib_async.

    Args:
        host: IB Gateway host (default 127.0.0.1).
        port: IB Gateway port. Paper: 4002 (Gateway) / 7497 (TWS). Live: 4001 / 7496.
        client_id: Must be unique per process to avoid IBKR clientId collisions.

    Example:
        loader = IBKRHistoryLoader(port=4002)
        bars = await loader.fetch("MNG", bar_size="5 mins", duration="3 M")
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 4002, client_id: int = 10) -> None:
        self._host = host
        self._port = port
        self._client_id = client_id
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)

    async def fetch(
        self,
        symbol: str,
        bar_size: str = "5 mins",
        duration: str = "3 M",
        use_cache: bool = True,
    ) -> pd.DataFrame:
        """Download OHLCV bars from IBKR, returning a DataFrame.

        Args:
            symbol: e.g. "MNG". Only MNG is mapped to a contract currently.
            bar_size: IBKR bar size string — "1 min", "5 mins", "1 hour", "1 day", etc.
            duration: IBKR duration string — "3 M", "1 Y", "60 D", etc.
            use_cache: If True, return cached result when available.

        Returns:
            pd.DataFrame with DatetimeIndex (UTC) and columns: open, high, low, close, volume.
        """
        cache_key = f"{symbol}_{bar_size}_{duration}".replace(" ", "_")
        cache_path = _CACHE_DIR / f"{cache_key}.pkl"

        if use_cache and cache_path.exists():
            log.info("Cache hit: %s", cache_path)
            with open(cache_path, "rb") as f:
                return pickle.load(f)

        log.info("Fetching %s bars for %s over %s from IBKR…", bar_size, symbol, duration)
        df = await self._download(symbol, bar_size, duration)

        if use_cache and not df.empty:
            with open(cache_path, "wb") as f:
                pickle.dump(df, f)
            log.info("Cached %d bars → %s", len(df), cache_path)

        return df

    async def _download(self, symbol: str, bar_size: str, duration: str) -> pd.DataFrame:
        ib = IB()
        try:
            await ib.connectAsync(self._host, self._port, clientId=self._client_id)
            # Continuous future: spans rolls (an expiry-less Future is ambiguous).
            contract = continuous(symbol)
            await ib.qualifyContractsAsync(contract)

            bars = await ib.reqHistoricalDataAsync(
                contract,
                endDateTime="",
                durationStr=duration,
                barSizeSetting=bar_size,
                whatToShow="TRADES",
                useRTH=True,
                formatDate=1,
            )

            if not bars:
                log.warning("No bars returned for %s", symbol)
                return pd.DataFrame()

            df = util.df(bars)[["date", "open", "high", "low", "close", "volume"]]
            df = df.rename(columns={"date": "timestamp"}).set_index("timestamp")
            df.index = pd.to_datetime(df.index, utc=True)
            return df.sort_index()

        except Exception as exc:
            log.error("Failed to fetch historical data: %s", exc)
            return pd.DataFrame()
        finally:
            ib.disconnect()

    @staticmethod
    def _resolve_contract(symbol: str):
        if symbol == "MNG":
            return _mng_contract()
        raise ValueError(f"No contract mapping for symbol: {symbol}")
