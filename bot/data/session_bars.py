"""Build CME-session 4H bars from 1-hour bars, dropping anything not yet complete.

Buckets match bot.research.data exactly: 18:00, 22:00, 02:00, 06:00, 10:00,
14:00 ET (the last one ends at the 17:00 ET close). The live runner and the
research backtest therefore see identical bars.

Example:
    bars_1h = await broker.history_1h("MGC", "1 Y")   # UTC index of bar starts
    h4 = session_4h_bars(bars_1h, now=pd.Timestamp.now(tz="UTC"))
"""

from __future__ import annotations

import pandas as pd

from bot.research.data import _decorate, resample

ONE_HOUR = pd.Timedelta(hours=1)
SESSION_CLOSE_ET_MIN = 17 * 60


def bucket_nominal_end(et_start: pd.Series) -> pd.Series:
    """Wall-clock ET end of the 4H session bucket a bar starts in (naive ET).

    Example:
        ends = bucket_nominal_end(h4["et"])
    """
    mins = (et_start - pd.Timedelta(hours=18)).dt.hour * 60 + et_start.dt.minute
    bucket_start = et_start - pd.to_timedelta(mins % 240, unit="min")
    end = bucket_start + pd.Timedelta(hours=4)
    # 14:00 bucket closes at 17:00, not 18:00
    is_last = bucket_start.dt.hour == 14
    return end.where(~is_last, bucket_start + pd.Timedelta(hours=3))


def session_4h_bars(bars_1h: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """Aggregate 1h bars into complete 4H session bars.

    Args:
        bars_1h: DataFrame with UTC DatetimeIndex of bar starts and
                 columns open, high, low, close, volume.
        now: Current time (UTC, tz-aware). Partial hours and buckets whose
             nominal end is after `now` are dropped.

    Returns:
        4H frame with open/high/low/close/volume/start/end/et/tdate.

    Example:
        h4 = session_4h_bars(df_1h, pd.Timestamp.now(tz="UTC"))
    """
    df = bars_1h[["open", "high", "low", "close", "volume"]].astype(float).copy()
    df["start"] = pd.DatetimeIndex(df.index).tz_convert("UTC")
    df = df[df["start"] + ONE_HOUR <= now].reset_index(drop=True)
    if df.empty:
        return df
    df = _decorate(df, ONE_HOUR)
    h4 = resample(df, "4H", base=ONE_HOUR)
    nominal_end_et = bucket_nominal_end(h4["et"])
    now_et = now.tz_convert("America/New_York").tz_localize(None)
    return h4[nominal_end_et <= now_et].reset_index(drop=True)
