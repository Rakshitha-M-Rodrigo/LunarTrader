from datetime import datetime, time, timezone
import zoneinfo


NYMEX_TZ = zoneinfo.ZoneInfo("America/New_York")


def now_nymex() -> datetime:
    return datetime.now(tz=NYMEX_TZ)


def session_date_str() -> str:
    """YYYY-MM-DD in exchange local time — used as a daily P&L key."""
    return now_nymex().strftime("%Y-%m-%d")


def is_before_time(t: time) -> bool:
    return now_nymex().time() < t


def is_after_time(t: time) -> bool:
    return now_nymex().time() >= t


def to_nymex(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=NYMEX_TZ)
    return dt.astimezone(NYMEX_TZ)
