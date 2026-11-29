"""
LunarTrader — 4H swing entry point (TrendlineBreak4H on MGC by default).

Paper trading mode (default): IB Gateway on port 4002. Separate process from
main.py (ORB on MNG); uses client id ibkr_client_id + 10 to avoid collisions.

Runs one decision tick shortly after every 4H CME session bucket closes
(22:00, 02:00, 06:00, 10:00, 14:00 ET; the 17:00 close is handled at the 18:00
reopen) and once at startup. Ticks while the market is closed do nothing.

Usage:
    python swing_main.py                 # MGC
    python swing_main.py --symbol 1OZ    # 1-ounce gold (small accounts)
    python swing_main.py --symbol MGC --once
"""

import argparse
import asyncio
import logging
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from bot.config.loader import load_config
from bot.execution.contracts import is_stock
from bot.execution.ibkr_broker import IBKRBroker
from bot.portfolio.tracker import PortfolioTracker
from bot.risk.engine import CONTRACTS, RiskEngine
from bot.runners.swing_4h import Swing4HController
from bot.strategies.trendline_break_4h import TrendlineBreak4H
from bot.utils.logger import setup_logging

from main import _build_dispatcher

ET = ZoneInfo("America/New_York")

# Symbols with a recorded backtest + live-path replay (domain rule: no live
# strategy without a backtest). MNG was backtested 2026-11-29 on Databento 1h
# (NG and MNG charts, scripts/research_universe.py) and FAILED: 2022-24 PF 0.58
# (NG chart) / 0.34 (MNG chart). It stays refused for this strategy.
# GLD: Databento XNAS 1h, 2022-24 PF 1.98 / 2025-26 1.87, random-direction p 0.01.
VALIDATED_SYMBOLS = {"MGC", "1OZ", "GLD"}
# Thin contracts traded from a liquid twin's chart (same underlying).
# 1OZ from MGC: 2025-26 PF 1.38 -> 1.80, random-direction p 0.23 -> 0.07.
SIGNAL_SOURCE = {"1OZ": "MGC"}
# Median initial risk per contract in the 2025-26 OOS backtest (USD).
# 2025-26 medians with the 0.75-ATR stop buffer (gold ATR is large at ~$4,000/oz).
MEDIAN_RISK_USD = {"MGC": 1021.0, "1OZ": 102.0, "GLD": 6.0}   # GLD: per share
# The 14:00-17:00 bar is acted on at the 18:00 reopen (17:00-18:00 is the Globex halt).
BOUNDARY_HOURS = (22, 2, 6, 10, 14, 18)
# Stocks trade 04:00-20:00 ET: the 18:00-22:00 bucket (post-market) is acted on at the
# 04:00 pre-market open; 22:00/02:00 ticks would find the market closed.
STOCK_BOUNDARY_HOURS = (4, 6, 10, 14, 18)
# One IBKR client id per symbol process (base + offset), so runners can run together.
CLIENT_ID_OFFSET = {"MGC": 10, "1OZ": 11, "GLD": 12}
DELAY = timedelta(minutes=2)   # let IBKR finalise the last 1h bar


def next_run(now_et: datetime, hours: tuple = BOUNDARY_HOURS) -> datetime:
    """Next bucket close + DELAY strictly after `now_et` (tz-aware ET).

    Example:
        next_run(datetime(2026, 12, 1, 10, 5, tzinfo=ET))  # -> 14:02 ET
    """
    day = now_et.replace(hour=0, minute=0, second=0, microsecond=0)
    cands = [day + timedelta(days=d, hours=h) + DELAY for d in (0, 1) for h in hours]
    return min(c for c in cands if c > now_et)


async def run(symbol: str, once: bool) -> None:
    config = load_config()
    log = logging.getLogger("swing_main")
    log.info("Swing runner starting — %s — environment %s", symbol, config.environment)

    dispatcher = _build_dispatcher(config)
    risk = RiskEngine(
        max_risk_per_trade_pct=config.max_risk_per_trade_pct,
        daily_loss_limit_pct=config.daily_loss_limit_pct,
        max_open_positions=config.max_open_positions,
        max_contracts_per_symbol=config.max_contracts_per_symbol,
        min_one_max_risk_pct=config.min_one_max_risk_pct,
    )
    strategy = TrendlineBreak4H(symbol, {"tick_size": CONTRACTS[symbol].tick_size})
    broker = IBKRBroker(host=config.ibkr_host, port=config.ibkr_port,
                        client_id=config.ibkr_client_id + CLIENT_ID_OFFSET.get(symbol, 10))
    await broker.connect()
    equity = await broker.account_equity()
    budget = equity * config.max_risk_per_trade_pct
    if config.min_one_max_risk_pct > config.daily_loss_limit_pct:
        log.warning("MIN_ONE_MAX_RISK_PCT %.1f%% > DAILY_LOSS_LIMIT_PCT %.1f%%: one min-one trade can "
                    "lose more than the daily limit (the limit then blocks further entries that day).",
                    100 * config.min_one_max_risk_pct, 100 * config.daily_loss_limit_pct)
    med = MEDIAN_RISK_USD.get(symbol)
    if med and budget < med:
        if config.min_one_max_risk_pct and med <= equity * config.min_one_max_risk_pct:
            log.warning("Risk budget $%.0f < median %s stop $%.0f: min-one rule (cap %.0f%%) "
                        "will take 1 contract on most signals.", budget, symbol, med,
                        100 * config.min_one_max_risk_pct)
        else:
            log.warning("Risk budget $%.0f < median %s stop $%.0f: many signals will size to 0. "
                        "See scripts/research_sizing.py for minimum account sizes.", budget, symbol, med)
    await dispatcher.on_session_start(f"{config.environment} — swing {symbol}")
    ctl = Swing4HController(strategy, risk, broker, dispatcher, PortfolioTracker(),
                            Path(f"logs/swing_4h_{symbol}.json"),
                            signal_symbol=SIGNAL_SOURCE.get(symbol))
    if symbol in SIGNAL_SOURCE:
        log.info("%s signals come from %s bars", symbol, SIGNAL_SOURCE[symbol])
    try:
        while True:
            try:
                if not broker.is_connected():
                    log.warning("IBKR disconnected — reconnecting")
                    await broker.connect()
                status = await ctl.tick(pd.Timestamp.now(tz="UTC"))
                log.info("tick %s: %s", symbol, status)
            except Exception as exc:  # keep running; stops live at the broker
                log.exception("tick failed")
                await dispatcher.on_error(f"swing {symbol} tick failed: {exc}")
            if once:
                break
            wake = next_run(datetime.now(ET), STOCK_BOUNDARY_HOURS if is_stock(symbol) else BOUNDARY_HOURS)
            log.info("next tick at %s", wake.isoformat())
            await asyncio.sleep(max(1.0, (wake - datetime.now(ET)).total_seconds()))
    finally:
        await broker.disconnect()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="MGC", choices=sorted(CONTRACTS))
    ap.add_argument("--once", action="store_true", help="run a single tick and exit")
    args = ap.parse_args()
    if args.symbol not in VALIDATED_SYMBOLS:
        raise SystemExit(f"{args.symbol} has no 4H backtest yet; refusing to trade it "
                         f"(validated: {sorted(VALIDATED_SYMBOLS)}).")
    setup_logging(load_config().log_level)
    asyncio.run(run(args.symbol, args.once))


if __name__ == "__main__":
    main()
