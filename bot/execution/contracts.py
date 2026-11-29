"""Futures contract selection and roll rules shared by broker, feed and history.

`Future(symbol="MNG", exchange="NYMEX")` without an expiry is ambiguous and
IBKR refuses to qualify it. Everything that needs a tradeable contract goes
through `pick_contract`, which chooses a specific month and defines when an
open position must roll.

Roll rules:
    MGC, 1OZ (COMEX, physically delivered): only active months G J M Q V Z;
        a month stops being tradeable METAL_FND_BUFFER_DAYS before the first
        day of its contract month (first notice day is the last business day
        of the prior month; IBKR liquidates longs before it).
    MNG (NYMEX, financially settled, monthly): a month stops being tradeable
        ENERGY_LTD_BUFFER_DAYS before its last trade date.

Example:
    det = [ContractInfo(1, "20261229", "202612"), ContractInfo(2, "20270224", "202702")]
    pick_contract("MGC", det, date(2026, 11, 26)).con_id   # -> 2 (Dec within FND buffer)
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta

EXCHANGES = {"MNG": "NYMEX", "MGC": "COMEX", "1OZ": "COMEX"}
# US stocks/ETFs: SMART-routed, primary exchange disambiguates the listing.
STOCKS = {"GLD": "ARCA"}


def is_stock(symbol: str) -> bool:
    return symbol in STOCKS


def stock_contract(symbol: str):
    """IBKR Stock contract (SMART route, USD).

    Example:
        c = stock_contract("GLD")
    """
    from ib_async import Stock
    return Stock(symbol, "SMART", "USD", primaryExchange=STOCKS[symbol])
METALS = {"MGC", "1OZ"}
METAL_ACTIVE_MONTHS = {2, 4, 6, 8, 10, 12}
METAL_FND_BUFFER_DAYS = 7
ENERGY_LTD_BUFFER_DAYS = 5


@dataclass(frozen=True)
class ContractInfo:
    """Minimal view of an IBKR ContractDetails row.

    Args:
        con_id: IBKR contract id.
        last_trade: lastTradeDateOrContractMonth, "YYYYMMDD".
        contract_month: "YYYYMM".
    """

    con_id: int
    last_trade: str
    contract_month: str


def _month_start(cm: str) -> date:
    return date(int(cm[:4]), int(cm[4:6]), 1)


def is_tradeable(symbol: str, info: ContractInfo, today: date) -> bool:
    """True if `info` may be held/entered on `today` under the roll rules.

    Example:
        is_tradeable("MNG", ContractInfo(1, "20261224", "202701"), date(2026, 12, 20))  # False
    """
    if symbol in METALS:
        if _month_start(info.contract_month).month not in METAL_ACTIVE_MONTHS:
            return False
        return today < _month_start(info.contract_month) - timedelta(days=METAL_FND_BUFFER_DAYS)
    ltd = datetime.strptime(info.last_trade[:8], "%Y%m%d").date()
    return today < ltd - timedelta(days=ENERGY_LTD_BUFFER_DAYS)


def pick_contract(symbol: str, contracts: list[ContractInfo], today: date) -> ContractInfo:
    """Nearest tradeable month for `symbol` on `today`.

    Raises:
        ValueError if no listed month qualifies.

    Example:
        c = pick_contract("1OZ", infos, date.today())
    """
    ok = sorted((c for c in contracts if is_tradeable(symbol, c, today)),
                key=lambda c: c.last_trade)
    if not ok:
        raise ValueError(f"no tradeable {symbol} contract on {today}")
    return ok[0]


def needs_roll(symbol: str, held: ContractInfo, contracts: list[ContractInfo],
               today: date) -> ContractInfo | None:
    """Return the contract to roll into, or None if `held` is still fine.

    Example:
        target = needs_roll("MGC", held, infos, date.today())
    """
    if is_tradeable(symbol, held, today):
        return None
    nxt = pick_contract(symbol, contracts, today)
    return None if nxt.con_id == held.con_id else nxt


# ── IBKR helpers (need a connected ib_async.IB) ───────────────────────────────

async def list_contract_infos(ib, symbol: str) -> tuple[list[ContractInfo], dict]:
    """All listed months for `symbol` as ContractInfo, plus conId -> Contract.

    Example:
        infos, by_id = await list_contract_infos(ib, "MGC")
    """
    from ib_async import Future

    details = await ib.reqContractDetailsAsync(
        Future(symbol=symbol, exchange=EXCHANGES[symbol], currency="USD"))
    infos, by_id = [], {}
    for d in details:
        c = d.contract
        cm = (d.contractMonth or c.lastTradeDateOrContractMonth[:6])
        infos.append(ContractInfo(c.conId, c.lastTradeDateOrContractMonth, cm))
        by_id[c.conId] = c
    return infos, by_id


async def resolve_tradeable(ib, symbol: str, today: date | None = None):
    """Qualified outright Future for the month `pick_contract` selects today.

    Example:
        contract = await resolve_tradeable(ib, "MNG")
    """
    infos, by_id = await list_contract_infos(ib, symbol)
    chosen = pick_contract(symbol, infos, today or date.today())
    c = by_id[chosen.con_id]
    c.exchange = EXCHANGES[symbol]
    return c


def continuous(symbol: str):
    """IBKR continuous-future contract for history requests (spans rolls)."""
    from ib_async import ContFuture

    return ContFuture(symbol=symbol, exchange=EXCHANGES[symbol], currency="USD")
