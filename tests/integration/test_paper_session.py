"""Integration tests — full paper trading flow against a live IB Gateway.

These tests exercise the real IBKR paper account (port 4002) via ib_async.
They are intentionally skipped when IB Gateway is not running.

HOW TO RUN
──────────
1. Open IB Gateway and log in with your paper account credentials.
2. Enable socket API: Edit → Global Configuration → API → Settings
   → Enable Socket Client, port 4002, allow localhost connections.
3. Set the environment variable before running:

       export IBKR_PAPER_RUNNING=1

4. Run just this file from the project root:

       .venv/bin/python -m pytest tests/integration/test_paper_session.py -v

   Or run all tests (unit tests will still pass; integration tests auto-skip
   when IBKR_PAPER_RUNNING is not set):

       .venv/bin/python -m pytest tests/ -v

WHAT THESE TESTS DO
───────────────────
- Connect to IB Gateway paper on 127.0.0.1:4002
- Pull 1 bar of MNG historical data and verify it is a valid OHLCV record
- Verify that account equity is a positive float
- All tests are read-only — they do NOT place any orders
"""

import asyncio
import os
import unittest

import pandas as pd


# ── Guard: skip entire module if IB Gateway is not declared running ─────────────
_IBKR_RUNNING = os.getenv("IBKR_PAPER_RUNNING")
_SKIP_REASON = "IB Gateway paper not running — set IBKR_PAPER_RUNNING=1 and restart IB Gateway"


@unittest.skipUnless(_IBKR_RUNNING, _SKIP_REASON)
class TestIBKRPaperConnection(unittest.TestCase):
    """Verifies that IB Gateway paper is reachable and returns account data.

    Tests:
        - Connect and disconnect without error
        - Account equity is a positive float
    """

    IBKR_HOST = "127.0.0.1"
    IBKR_PORT = 4002
    CLIENT_ID = 99   # dedicated client_id for integration tests

    def setUp(self):
        """Import ib_async and instantiate the IB client."""
        try:
            from ib_async import IB
        except ImportError:
            self.skipTest("ib_async is not installed")
        self._IB = IB
        self.ib = IB()

    def tearDown(self):
        """Disconnect after each test."""
        if self.ib.isConnected():
            self.ib.disconnect()

    def _run(self, coro):
        """Helper to run an async coroutine from a sync test method."""
        return asyncio.get_event_loop().run_until_complete(coro)

    def test_connect_and_disconnect(self):
        """Connects to IB Gateway paper and confirms the connection succeeds."""
        async def _connect():
            await self.ib.connectAsync(self.IBKR_HOST, self.IBKR_PORT, clientId=self.CLIENT_ID)
            self.assertTrue(self.ib.isConnected(), "Expected IB Gateway to be connected")
            self.ib.disconnect()

        self._run(_connect())

    def test_account_equity_is_positive(self):
        """Connected account returns a positive net liquidation value."""
        async def _check_equity():
            await self.ib.connectAsync(self.IBKR_HOST, self.IBKR_PORT, clientId=self.CLIENT_ID)
            values = self.ib.accountValues()
            nlv = None
            for v in values:
                if v.tag == "NetLiquidation" and v.currency == "USD":
                    nlv = float(v.value)
                    break
            self.assertIsNotNone(nlv, "NetLiquidation not found in accountValues()")
            self.assertGreater(nlv, 0.0, f"Expected positive equity, got {nlv}")

        self._run(_check_equity())


@unittest.skipUnless(_IBKR_RUNNING, _SKIP_REASON)
class TestMNGDataFeed(unittest.TestCase):
    """Verifies that IBKR returns valid OHLCV data for the MNG contract.

    Tests:
        - Pull 1 bar of MNG data
        - Verify the result is a non-empty DataFrame with expected columns
        - Verify all OHLCV values are positive floats
    """

    IBKR_HOST = "127.0.0.1"
    IBKR_PORT = 4002
    CLIENT_ID = 98   # different from connection tests to avoid socket collision

    def setUp(self):
        try:
            from ib_async import IB, Future, util
        except ImportError:
            self.skipTest("ib_async is not installed")
        self._IB = IB
        self._Future = Future
        self._util = util
        self.ib = IB()

    def tearDown(self):
        if self.ib.isConnected():
            self.ib.disconnect()

    def _run(self, coro):
        return asyncio.get_event_loop().run_until_complete(coro)

    def test_mng_historical_bar_is_valid_ohlcv(self):
        """Pull 1 five-minute bar for MNG and verify it has valid OHLCV columns."""
        async def _fetch():
            await self.ib.connectAsync(self.IBKR_HOST, self.IBKR_PORT, clientId=self.CLIENT_ID)

            contract = self._Future(symbol="MNG", exchange="NYMEX", currency="USD")
            await self.ib.qualifyContractsAsync(contract)

            raw = await self.ib.reqHistoricalDataAsync(
                contract,
                endDateTime="",
                durationStr="1 D",
                barSizeSetting="5 mins",
                whatToShow="TRADES",
                useRTH=True,
            )
            self.ib.disconnect()
            return raw

        raw = self._run(_fetch())

        self.assertGreater(len(raw), 0, "Expected at least 1 bar from IBKR for MNG")

        df = self._util.df(raw)
        self.assertIsInstance(df, pd.DataFrame)

        for col in ("open", "high", "low", "close", "volume"):
            self.assertIn(col, df.columns, f"Missing OHLCV column: {col}")

        last = df.iloc[-1]
        for col in ("open", "high", "low", "close"):
            val = float(last[col])
            self.assertGreater(val, 0.0, f"{col} must be positive, got {val}")

        self.assertGreaterEqual(float(last["high"]), float(last["low"]),
                                "high must be >= low")
        self.assertGreaterEqual(float(last["high"]), float(last["close"]),
                                "high must be >= close")
        self.assertLessEqual(float(last["low"]), float(last["close"]),
                             "low must be <= close")

    def test_mng_contract_qualifies_without_error(self):
        """MNG Future contract qualifies successfully (IBKR recognises the symbol)."""
        async def _qualify():
            await self.ib.connectAsync(self.IBKR_HOST, self.IBKR_PORT, clientId=self.CLIENT_ID)
            contract = self._Future(symbol="MNG", exchange="NYMEX", currency="USD")
            qualified = await self.ib.qualifyContractsAsync(contract)
            self.ib.disconnect()
            return qualified

        qualified = self._run(_qualify())
        self.assertEqual(len(qualified), 1, "Expected exactly 1 qualified MNG contract")
        self.assertIsNotNone(qualified[0].conId, "Qualified contract must have a conId")
        self.assertGreater(qualified[0].conId, 0, "conId must be a positive integer")


if __name__ == "__main__":
    unittest.main()
