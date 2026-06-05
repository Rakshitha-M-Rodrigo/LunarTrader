"""Contract roll utility for MNG (Micro Henry Hub Natural Gas) front-month futures.

NYMEX Natural Gas futures (NG and MNG) expire on the third business day prior to
the first calendar day of the delivery month. In practice, most traders and algos
roll 5 calendar days before the first of the delivery month to avoid illiquidity
near expiry.

This module provides helpers to:
  - Calculate how many calendar days remain until a contract month expires
  - Decide whether it is time to roll the front-month contract

Usage:
    from bot.utils.contract_roll import days_to_expiry, should_roll

    # Check the currently-active front-month (e.g. "202507" = July 2025)
    days_left = days_to_expiry("202507")
    if should_roll("202507"):
        # Switch to the next contract month before placing orders
        ...

Integration notes:
    - IBKRBroker._qualify_contract() should call should_roll() before qualifying the
      MNG contract; if True, advance to the next month's contract.
    - IBKRFeed._resolve_contract() (and _warm_up_history) should do the same check
      so live bars are always sourced from the active front-month contract.
    - See bot/execution/ibkr_broker.py::_qualify_contract and
      bot/data/feeds/ibkr_feed.py::_resolve_contract for the integration points.
"""

from __future__ import annotations

import calendar
from datetime import date, timedelta


def _last_day_of_month(year: int, month: int) -> date:
    """Return the last calendar day of the given year/month."""
    _, last = calendar.monthrange(year, month)
    return date(year, month, last)


def expiry_date(contract_month: str) -> date:
    """Calculate the approximate expiry date for a NYMEX MNG contract month.

    The NYMEX MNG contract expires on the third business day prior to the first
    calendar day of the delivery month (i.e. roughly the 27th–28th of the month
    before delivery). This function uses a simplified calendar approximation:
    it counts 3 business days back from the first of the delivery month.

    Args:
        contract_month: Six-character string "YYYYMM" (e.g. "202507" for July 2025).

    Returns:
        Approximate expiry date as a `datetime.date` object.

    Example:
        >>> from bot.utils.contract_roll import expiry_date
        >>> expiry_date("202507")  # July 2025 contract
        datetime.date(2025, 6, 26)
    """
    if len(contract_month) != 6 or not contract_month.isdigit():
        raise ValueError(f"contract_month must be 'YYYYMM', got: {contract_month!r}")

    year = int(contract_month[:4])
    month = int(contract_month[4:])

    # First calendar day of the delivery month
    delivery_start = date(year, month, 1)

    # Walk back 3 business days (skip weekends; ignores public holidays)
    business_days_back = 0
    current = delivery_start - timedelta(days=1)
    while business_days_back < 3:
        if current.weekday() < 5:  # Mon–Fri
            business_days_back += 1
            if business_days_back < 3:
                current -= timedelta(days=1)
        else:
            current -= timedelta(days=1)

    return current


def days_to_expiry(contract_month: str, reference_date: date | None = None) -> int:
    """Return the number of calendar days until the MNG contract expires.

    Args:
        contract_month: Six-character string "YYYYMM" (e.g. "202507" for July 2025).
        reference_date: The date to count from. Defaults to `date.today()`.

    Returns:
        Integer number of calendar days remaining. Negative if already expired.

    Example:
        >>> from datetime import date
        >>> from bot.utils.contract_roll import days_to_expiry
        >>> # Suppose today is 2025-06-20 and the contract expires 2025-06-26
        >>> days_to_expiry("202507", reference_date=date(2025, 6, 20))
        6
    """
    if reference_date is None:
        reference_date = date.today()
    exp = expiry_date(contract_month)
    return (exp - reference_date).days


def should_roll(
    contract_month: str,
    days_before_expiry: int = 5,
    reference_date: date | None = None,
) -> bool:
    """Return True when the contract is within `days_before_expiry` calendar days of expiry.

    Call this before qualifying any MNG contract in ibkr_broker.py or ibkr_feed.py.
    If True, advance `contract_month` to the next delivery month before placing orders
    or subscribing to market data.

    Args:
        contract_month: Six-character string "YYYYMM".
        days_before_expiry: Roll threshold in calendar days (default 5).
        reference_date: Date to evaluate from. Defaults to `date.today()`.

    Returns:
        True if the contract should be rolled now.

    Example:
        >>> from datetime import date
        >>> from bot.utils.contract_roll import should_roll
        >>> # 3 days left, threshold is 5 → should roll
        >>> should_roll("202507", days_before_expiry=5, reference_date=date(2025, 6, 23))
        True
        >>> # 10 days left → no roll yet
        >>> should_roll("202507", days_before_expiry=5, reference_date=date(2025, 6, 16))
        False
    """
    return days_to_expiry(contract_month, reference_date) <= days_before_expiry


def next_contract_month(contract_month: str) -> str:
    """Return the contract month string for the month immediately following `contract_month`.

    Args:
        contract_month: Six-character string "YYYYMM".

    Returns:
        Next month as "YYYYMM" (e.g. "202507" → "202508").

    Example:
        >>> from bot.utils.contract_roll import next_contract_month
        >>> next_contract_month("202512")
        '202601'
        >>> next_contract_month("202507")
        '202508'
    """
    year = int(contract_month[:4])
    month = int(contract_month[4:])
    if month == 12:
        return f"{year + 1:04d}01"
    return f"{year:04d}{month + 1:02d}"
