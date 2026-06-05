"""EIA Natural Gas Storage Report — blackout window utility.

The U.S. Energy Information Administration (EIA) publishes the Weekly Natural Gas
Storage Report every Thursday at 10:30 AM Eastern Time. This report is one of the
highest-impact scheduled events for natural gas futures: prices can spike or gap
10–40 ticks in seconds. Entering a new position around this window is extremely
risky for short-term strategies.

Blackout window: 10:15 AM – 10:45 AM ET on every Thursday.

Usage:
    from bot.utils.eia_calendar import is_eia_blackout
    from datetime import datetime
    import zoneinfo

    dt = datetime.now(tz=zoneinfo.ZoneInfo("America/New_York"))
    if is_eia_blackout(dt):
        return None  # skip signal generation
"""

from datetime import datetime, time
import zoneinfo


# EIA report publishes every Thursday
_THURSDAY = 3   # weekday() index: Mon=0, …, Thu=3, Fri=4

# 10:15 – 10:45 AM ET blackout window (pre + post publication)
_BLACKOUT_START = time(10, 15)
_BLACKOUT_END = time(10, 45)

NY_TZ = zoneinfo.ZoneInfo("America/New_York")


def is_eia_blackout(dt: datetime) -> bool:
    """Return True if *dt* falls within the EIA Natural Gas Storage blackout window.

    The blackout window is 10:15–10:45 AM ET on every Thursday. During this window,
    new entry signals from short-term strategies (ORB, VWAP day) should be suppressed
    to avoid unpredictable fills during the EIA price shock.

    Swing strategies that are already in a position before the window are unaffected
    by this function — it only gates NEW signal generation.

    Args:
        dt: A timezone-aware datetime object. If naive, it is treated as ET.

    Returns:
        True if `dt` is a Thursday between 10:15 and 10:45 AM ET, False otherwise.

    Example:
        >>> from datetime import datetime
        >>> import zoneinfo
        >>> ny = zoneinfo.ZoneInfo("America/New_York")
        >>> # Thursday 10:30 AM ET
        >>> dt = datetime(2025, 1, 16, 10, 30, 0, tzinfo=ny)
        >>> is_eia_blackout(dt)
        True
        >>> # Thursday 10:14 AM ET — not yet in window
        >>> dt2 = datetime(2025, 1, 16, 10, 14, 0, tzinfo=ny)
        >>> is_eia_blackout(dt2)
        False
        >>> # Friday 10:30 AM ET — not Thursday
        >>> dt3 = datetime(2025, 1, 17, 10, 30, 0, tzinfo=ny)
        >>> is_eia_blackout(dt3)
        False
    """
    # Normalise to ET
    if dt.tzinfo is None:
        dt_et = dt.replace(tzinfo=NY_TZ)
    else:
        dt_et = dt.astimezone(NY_TZ)

    if dt_et.weekday() != _THURSDAY:
        return False

    bar_time = dt_et.time()
    return _BLACKOUT_START <= bar_time < _BLACKOUT_END


def eia_blackout_description() -> str:
    """Human-readable description of the blackout window (for logging/docs).

    Returns:
        A string suitable for log messages.

    Example:
        >>> eia_blackout_description()
        'EIA Natural Gas Storage blackout: Thursdays 10:15–10:45 AM ET'
    """
    return "EIA Natural Gas Storage blackout: Thursdays 10:15–10:45 AM ET"
