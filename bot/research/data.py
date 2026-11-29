"""Load Databento back-adjusted bars and build aligned 5m / 15m / 4H / daily frames.

Every frame carries:
    open, high, low, close, volume  — OHLCV (back-adjusted, additive)
    start  — bar start, UTC
    end    — time the bar is complete and tradable-on, UTC (last 5m start + 5m)
    et     — bar start, naive America/New_York wall clock
    tdate  — CME trading date (a bar at/after 18:00 ET belongs to the next date)

Higher-timeframe values are attached to lower-timeframe bars with
`align_htf`, which only uses HTF bars whose `end` <= the LTF bar's `end`.
That is the no-look-ahead guarantee the tests check.

Example:
    frames = load_frames("/path/databento", "GC")
    f15 = frames["15m"]
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from bot.research.specs import FILE_SYMBOL

FIVE_MIN = pd.Timedelta(minutes=5)


def load_5m(data_dir: str | Path, root: str, adjusted: bool = True) -> pd.DataFrame:
    """Read the 5-minute Databento CSV for `root`.

    Args:
        data_dir: Folder holding `<SYM>_ohlcv-5m[_backadj].csv`.
        root: Contract root, e.g. "GC" or "MES".
        adjusted: Use the back-adjusted file (default) to remove roll gaps.

    Returns:
        Frame with the columns described in the module docstring.

    Example:
        df = load_5m("~/Downloads/databento", "NQ")
    """
    sym = FILE_SYMBOL[root]
    name = f"{sym}_ohlcv-5m_backadj.csv" if adjusted else f"{sym}_ohlcv-5m.csv"
    raw = pd.read_csv(Path(data_dir).expanduser() / name,
                      usecols=["ts_utc", "open", "high", "low", "close", "volume"])
    start = pd.to_datetime(raw["ts_utc"], utc=True)
    out = raw[["open", "high", "low", "close", "volume"]].astype(float).copy()
    out["start"] = start
    out = out.sort_values("start").drop_duplicates("start").reset_index(drop=True)
    return _decorate(out, FIVE_MIN)


def _decorate(df: pd.DataFrame, period: pd.Timedelta) -> pd.DataFrame:
    df = df.copy()
    df["end"] = df["start"] + period
    df["et"] = df["start"].dt.tz_convert("America/New_York").dt.tz_localize(None)
    df["tdate"] = (df["et"] + pd.Timedelta(hours=6)).dt.normalize()
    return df


def _agg(df5: pd.DataFrame, key: pd.Series, base: pd.Timedelta = FIVE_MIN) -> pd.DataFrame:
    g = df5.groupby(key.values, sort=True)
    out = pd.DataFrame({
        "open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
        "close": g["close"].last(), "volume": g["volume"].sum(),
        "start": g["start"].first(), "end": g["start"].last() + base,
        "et": g["et"].first(), "tdate": g["tdate"].first(),
    })
    return out.sort_values("start").reset_index(drop=True)


def resample(df5: pd.DataFrame, tf: str, base: pd.Timedelta = FIVE_MIN) -> pd.DataFrame:
    """Aggregate 5m bars into "15m", "4H" (CME-session aligned from 18:00 ET) or "D".

    Args:
        df5: Output of `load_5m`.
        tf: One of "5m", "15m", "4H", "D".
        base: Period of the input bars (5m default; live 4H uses 1h input).

    Returns:
        Aggregated frame. `end` is the completion time of the last 5m bar inside it.

    Example:
        d = resample(load_5m(path, "GC"), "D")
    """
    if tf == "5m":
        return df5.copy()
    if tf == "15m":
        key = df5["start"].dt.floor("15min").astype("int64")
    elif tf == "4H":
        mins = ((df5["et"] - pd.Timedelta(hours=18)).dt.hour * 60
                + df5["et"].dt.minute)
        bucket = (mins // 240).astype("int64")
        key = df5["tdate"].astype("int64") // 10**9 * 10 + bucket
    elif tf == "D":
        key = df5["tdate"].astype("int64")
    else:
        raise ValueError(f"unknown timeframe {tf}")
    return _agg(df5, key, base)


def load_frames(data_dir: str | Path, root: str,
                tfs: tuple[str, ...] = ("5m", "15m", "4H", "D")) -> dict[str, pd.DataFrame]:
    """Load 5m once and build every requested timeframe.

    Example:
        frames = load_frames("~/Downloads/databento", "MES")
    """
    df5 = load_5m(data_dir, root)
    return {tf: resample(df5, tf) for tf in tfs}


def align_htf(ltf: pd.DataFrame, htf: pd.DataFrame, cols: list[str],
              prefix: str) -> pd.DataFrame:
    """Attach HTF columns to LTF bars using only HTF bars complete by LTF close.

    Args:
        ltf: Lower-timeframe frame (needs `end`).
        htf: Higher-timeframe frame (needs `end` and `cols`).
        cols: HTF columns to carry.
        prefix: Prefix for the new columns, e.g. "d_".

    Returns:
        `ltf` copy with `prefix+col` columns added.

    Example:
        f15 = align_htf(f15, daily, ["bias"], "d_")
    """
    left = ltf.reset_index(drop=True).copy()
    right = htf[["end"] + cols].rename(columns={c: prefix + c for c in cols})
    right = right.rename(columns={"end": "_htf_end"}).sort_values("_htf_end")
    merged = pd.merge_asof(left.sort_values("end"), right, left_on="end",
                           right_on="_htf_end", direction="backward",
                           allow_exact_matches=True)
    return merged.drop(columns="_htf_end").sort_values("start").reset_index(drop=True)


def split_mask(df: pd.DataFrame, oos_start: str = "2025-01-01") -> np.ndarray:
    """Boolean array: True where the bar is in the out-of-sample window."""
    return (df["tdate"] >= pd.Timestamp(oos_start)).to_numpy()
