#!/usr/bin/env python3
"""Standalone CLI backtest runner for LunarTrader strategies.

Runs a chosen strategy through BacktestEngine against historical OHLCV data,
prints a full summary, and writes a trade-by-trade CSV to logs/.

Supports two data sources:
  --source csv    Load bars from a local CSV file (works without IBKR connection).
                  The CSV must have columns: timestamp, open, high, low, close, volume
                  with an ISO-format timestamp index.
  --source ibkr   Pull historical bars live from IBKR (requires IB Gateway running).

Usage examples:
    # Offline backtest from CSV (no IBKR needed)
    python scripts/backtest_run.py \\
        --symbol MNG \\
        --strategy orb \\
        --source csv \\
        --csv-file data/MNG_5m.csv

    # Live backtest from IBKR with 6 months of data
    python scripts/backtest_run.py \\
        --symbol MNG \\
        --strategy vwap_day \\
        --source ibkr \\
        --duration "6 M" \\
        --bar-size "5 mins"

    # Trendline swing from CSV
    python scripts/backtest_run.py \\
        --symbol MNG \\
        --strategy trendline \\
        --source csv \\
        --csv-file data/MNG_1d.csv \\
        --trendline-config trendlines.json
"""

import argparse
import asyncio
import csv
import json
import logging
import sys
from datetime import date, datetime
from pathlib import Path

import pandas as pd

# ── Ensure project root is on sys.path ─────────────────────────────────────────
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from bot.backtest.engine import BacktestEngine
from bot.strategies.opening_range_breakout import OpeningRangeBreakout
from bot.strategies.vwap_bounce import VWAPBounce
from bot.strategies.trendline_swing import TrendLineSwing, TrendLine
from bot.utils.logger import setup_logging

log = logging.getLogger("backtest_run")

# ── Strategy registry ──────────────────────────────────────────────────────────

STRATEGY_NAMES = {
    "orb": "OpeningRangeBreakout",
    "vwap_day": "VWAPBounce (day)",
    "vwap_swing": "VWAPBounce (swing)",
    "trendline": "TrendLineSwing",
}


def _build_strategy(args):
    """Instantiate the chosen strategy from CLI args.

    Args:
        args: Parsed argparse namespace.

    Returns:
        A BaseStrategy instance ready for BacktestEngine.run().

    Raises:
        SystemExit: If strategy name is unrecognised or required params are missing.
    """
    name = args.strategy.lower()

    if name == "orb":
        return OpeningRangeBreakout(
            symbol=args.symbol,
            params={
                "opening_range_minutes": 30,
                "bar_minutes": 5,
                "rr_ratio": 2.0,
                "tick_size": 0.001,
                "stop_buffer_ticks": 2,
                "vwap_filter": False,
            },
        )

    if name == "vwap_day":
        return VWAPBounce(
            symbol=args.symbol,
            params={
                "mode": "day",
                "bar_minutes": 5,
                "rr_ratio": 2.0,
                "touch_tolerance_std": 0.5,
                "std_bands": 1.0,
            },
        )

    if name == "vwap_swing":
        anchor = getattr(args, "anchor_date", None)
        if not anchor:
            log.error("--anchor-date is required for vwap_swing strategy")
            sys.exit(1)
        return VWAPBounce(
            symbol=args.symbol,
            params={
                "mode": "swing",
                "anchor_date": anchor,
                "rr_ratio": 2.5,
                "touch_tolerance_std": 0.5,
                "std_bands": 1.0,
            },
        )

    if name == "trendline":
        trendlines = _load_trendlines(getattr(args, "trendline_config", None))
        return TrendLineSwing(
            symbol=args.symbol,
            params={
                "trendlines": trendlines,
                "bounce_tolerance_pct": 0.005,
                "rr_ratio": 2.5,
                "stop_buffer_pct": 0.008,
            },
        )

    log.error("Unknown strategy %r. Choose from: %s", args.strategy, ", ".join(STRATEGY_NAMES))
    sys.exit(1)


def _load_trendlines(config_path: str | None) -> list[TrendLine]:
    """Load TrendLine definitions from a JSON file.

    Expected JSON format:
        [
          {
            "name": "NG support 1",
            "kind": "support",
            "p1": ["2024-10-01", 2.800],
            "p2": ["2025-01-15", 3.100]
          },
          ...
        ]

    Args:
        config_path: Path to the JSON file, or None to return an empty list.

    Returns:
        List of TrendLine instances (empty if config_path is None).
    """
    if not config_path:
        log.warning("No --trendline-config specified. Running trendline strategy with no lines.")
        return []

    p = Path(config_path)
    if not p.exists():
        log.error("Trendline config not found: %s", config_path)
        sys.exit(1)

    raw = json.loads(p.read_text())
    lines = []
    for item in raw:
        lines.append(TrendLine(
            name=item["name"],
            kind=item["kind"],
            p1=tuple(item["p1"]),
            p2=tuple(item["p2"]),
        ))
    log.info("Loaded %d trend lines from %s", len(lines), config_path)
    return lines


# ── Data loading ───────────────────────────────────────────────────────────────

def _load_csv(csv_file: str) -> pd.DataFrame:
    """Load OHLCV bars from a local CSV file.

    The CSV must have these columns (order/extras do not matter):
        timestamp, open, high, low, close, volume

    The timestamp column must be ISO-8601 format and will become the DatetimeIndex.
    Timezone-naive timestamps are treated as UTC.

    Args:
        csv_file: Path to the CSV file.

    Returns:
        DataFrame with DatetimeIndex and float OHLCV columns.

    Raises:
        SystemExit: If the file doesn't exist or is missing required columns.
    """
    p = Path(csv_file)
    if not p.exists():
        log.error("CSV file not found: %s", csv_file)
        sys.exit(1)

    df = pd.read_csv(csv_file, parse_dates=["timestamp"])
    required = {"timestamp", "open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        log.error("CSV missing columns: %s. Found: %s", missing, list(df.columns))
        sys.exit(1)

    df = df.set_index("timestamp")
    df.index = pd.to_datetime(df.index, utc=True)
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = df[col].astype(float)

    df = df.sort_index()
    log.info("Loaded %d bars from %s (%s → %s)", len(df), csv_file,
             df.index[0].date(), df.index[-1].date())
    return df


async def _load_ibkr(args) -> pd.DataFrame:
    """Pull historical bars from IBKR via ib_async.

    Requires IB Gateway running. Uses the settings from args (host, port, etc.)
    or falls back to localhost:4002 (paper gateway defaults).

    Args:
        args: Parsed argparse namespace with symbol, duration, bar_size, ibkr_host, ibkr_port.

    Returns:
        DataFrame with DatetimeIndex and float OHLCV columns.
    """
    try:
        from ib_async import IB, Future, util
    except ImportError:
        log.error("ib_async is not installed. Install it or use --source csv.")
        sys.exit(1)

    host = getattr(args, "ibkr_host", "127.0.0.1")
    port = getattr(args, "ibkr_port", 4002)

    ib = IB()
    log.info("Connecting to IBKR at %s:%d …", host, port)
    await ib.connectAsync(host, port, clientId=99)

    contract = Future(symbol=args.symbol, exchange="NYMEX", currency="USD")
    await ib.qualifyContractsAsync(contract)

    raw = await ib.reqHistoricalDataAsync(
        contract,
        endDateTime="",
        durationStr=args.duration,
        barSizeSetting=args.bar_size,
        whatToShow="TRADES",
        useRTH=True,
    )
    ib.disconnect()

    if not raw:
        log.error("No bars returned from IBKR for %s", args.symbol)
        sys.exit(1)

    df = util.df(raw)[["date", "open", "high", "low", "close", "volume"]]
    df = df.rename(columns={"date": "timestamp"}).set_index("timestamp")
    df.index = pd.to_datetime(df.index, utc=True)
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = df[col].astype(float)

    df = df.sort_index()
    log.info("Loaded %d bars from IBKR (%s → %s)", len(df),
             df.index[0].date(), df.index[-1].date())
    return df


# ── CSV report ─────────────────────────────────────────────────────────────────

def _save_trade_csv(results, strategy_name: str) -> Path:
    """Write trade-by-trade results to a CSV file in logs/.

    Columns: trade_n, side, entry_price, exit_price, contracts, pnl, bars_held,
             strategy, reason

    Args:
        results: BacktestResults instance.
        strategy_name: Short strategy identifier (used in filename).

    Returns:
        Path to the written CSV file.
    """
    logs_dir = _ROOT / "logs"
    logs_dir.mkdir(exist_ok=True)
    today = date.today().strftime("%Y-%m-%d")
    out_path = logs_dir / f"backtest_{strategy_name}_{today}.csv"

    fieldnames = [
        "trade_n", "side", "entry_price", "exit_price",
        "contracts", "pnl", "bars_held", "strategy", "reason",
    ]

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for n, trade in enumerate(results.trades, start=1):
            writer.writerow({
                "trade_n": n,
                "side": trade.signal.side.value,
                "entry_price": trade.entry_price,
                "exit_price": trade.exit_price,
                "contracts": trade.contracts,
                "pnl": round(trade.pnl, 2),
                "bars_held": trade.bars_held,
                "strategy": trade.signal.strategy,
                "reason": trade.signal.reason,
            })

    log.info("Trade CSV saved to %s", out_path)
    return out_path


# ── CLI ────────────────────────────────────────────────────────────────────────

def _parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LunarTrader — standalone backtest runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--symbol", default="MNG",
        help="Instrument symbol (default: MNG)",
    )
    parser.add_argument(
        "--strategy", required=True,
        choices=list(STRATEGY_NAMES),
        help="Strategy to backtest: orb | vwap_day | vwap_swing | trendline",
    )
    parser.add_argument(
        "--source", choices=["csv", "ibkr"], default="csv",
        help="Data source: 'csv' (offline) or 'ibkr' (live pull). Default: csv",
    )
    # CSV source
    parser.add_argument(
        "--csv-file", default=None,
        help="Path to OHLCV CSV file (required when --source csv)",
    )
    # IBKR source
    parser.add_argument(
        "--duration", default="6 M",
        help="IBKR historical data duration string (e.g. '6 M', '1 Y'). Default: '6 M'",
    )
    parser.add_argument(
        "--bar-size", default="5 mins",
        help="IBKR bar size setting (e.g. '5 mins', '1 day'). Default: '5 mins'",
    )
    parser.add_argument(
        "--ibkr-host", default="127.0.0.1",
        help="IB Gateway host (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--ibkr-port", type=int, default=4002,
        help="IB Gateway port (default: 4002 = paper)",
    )
    # Strategy-specific
    parser.add_argument(
        "--anchor-date", default=None,
        help="Anchor date for vwap_swing strategy (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--trendline-config", default=None,
        help="Path to JSON file with TrendLine definitions (for trendline strategy)",
    )
    # Engine
    parser.add_argument(
        "--initial-equity", type=float, default=10_000.0,
        help="Starting equity in USD (default: 10000)",
    )
    parser.add_argument(
        "--slippage-ticks", type=int, default=2,
        help="Assumed slippage per fill in ticks (default: 2)",
    )
    return parser.parse_args(argv)


async def _async_main(args) -> None:
    setup_logging("INFO")

    # ── Load data ──────────────────────────────────────────────────────────────
    if args.source == "csv":
        if not args.csv_file:
            log.error("--csv-file is required when --source csv")
            sys.exit(1)
        bars = _load_csv(args.csv_file)
    else:
        bars = await _load_ibkr(args)

    if bars.empty:
        log.error("No bars loaded — cannot run backtest.")
        sys.exit(1)

    # ── Build strategy and engine ──────────────────────────────────────────────
    strategy = _build_strategy(args)
    engine = BacktestEngine(
        strategy=strategy,
        initial_equity=args.initial_equity,
        slippage_ticks=args.slippage_ticks,
    )

    log.info(
        "Running backtest: strategy=%s symbol=%s bars=%d equity=$%.2f",
        STRATEGY_NAMES[args.strategy], args.symbol, len(bars), args.initial_equity,
    )

    # ── Run ────────────────────────────────────────────────────────────────────
    results = engine.run(bars)

    # ── Print summary ──────────────────────────────────────────────────────────
    print()
    print("=" * 60)
    print(results.summary())
    print("=" * 60)

    # ── Save CSV report ────────────────────────────────────────────────────────
    if results.trades:
        csv_path = _save_trade_csv(results, args.strategy)
        print(f"\nTrade log saved: {csv_path}")
    else:
        print("\nNo trades generated — no CSV written.")


def main(argv=None) -> None:
    """Entry point for the backtest CLI runner.

    Args:
        argv: Optional list of CLI args (defaults to sys.argv).
    """
    args = _parse_args(argv)
    asyncio.run(_async_main(args))


if __name__ == "__main__":
    main()
