"""VWAP and Anchored VWAP calculation utilities.

All functions are pure (no I/O, no state) and work on pandas DataFrames
so they can be called from both live strategies and the backtest engine.

VWAP formula:
    typical_price  = (high + low + close) / 3
    VWAP           = cumsum(typical_price × volume) / cumsum(volume)

Standard deviation bands:
    variance = cumsum((typical_price − VWAP)² × volume) / cumsum(volume)
    band_n   = VWAP ± n × sqrt(variance)

Example:
    vwap, upper1, lower1 = intraday_vwap_with_bands(today_bars, n_std=1.0)
    avwap = anchored_vwap(daily_bars, anchor_date="2025-01-06")
"""

from __future__ import annotations

import pandas as pd
import numpy as np


def _typical_price(bars: pd.DataFrame) -> pd.Series:
    return (bars["high"] + bars["low"] + bars["close"]) / 3


def intraday_vwap(bars: pd.DataFrame) -> pd.Series:
    """Compute intraday VWAP, resetting at the start of each calendar day.

    Args:
        bars: OHLCV DataFrame with DatetimeIndex (any tz or naive).
              Must contain columns: high, low, close, volume.

    Returns:
        pd.Series of VWAP values aligned to bars.index.

    Example:
        vwap = intraday_vwap(five_min_bars)
        current_vwap = float(vwap.iloc[-1])
    """
    tp = _typical_price(bars)
    tp_vol = tp * bars["volume"]

    dates = bars.index.normalize()          # floor to midnight (tz-aware safe)
    result = pd.Series(index=bars.index, dtype=float)

    for day in dates.unique():
        mask = dates == day
        cum_tp_vol = tp_vol[mask].cumsum()
        cum_vol = bars["volume"][mask].cumsum()
        result[mask] = cum_tp_vol / cum_vol.replace(0, np.nan)

    return result


def intraday_vwap_with_bands(
    bars: pd.DataFrame,
    n_std: float = 1.0,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Compute intraday VWAP + upper/lower standard deviation bands.

    Args:
        bars: OHLCV DataFrame with DatetimeIndex.
        n_std: Number of standard deviations for the bands (default 1.0).

    Returns:
        (vwap, upper_band, lower_band) — three pd.Series aligned to bars.index.

    Example:
        vwap, upper, lower = intraday_vwap_with_bands(bars, n_std=1.0)
        # upper2, lower2 = upper+std, lower-std  # for 2σ: call again with n_std=2.0
    """
    tp = _typical_price(bars)
    tp_vol = tp * bars["volume"]
    dates = bars.index.normalize()

    vwap = pd.Series(index=bars.index, dtype=float)
    upper = pd.Series(index=bars.index, dtype=float)
    lower = pd.Series(index=bars.index, dtype=float)

    for day in dates.unique():
        mask = dates == day
        cum_tp_vol = tp_vol[mask].cumsum()
        cum_vol = bars["volume"][mask].cumsum().replace(0, np.nan)
        v = cum_tp_vol / cum_vol
        vwap[mask] = v

        # Variance: cumsum((tp - vwap)^2 * volume) / cumsum(volume)
        deviation_sq_vol = ((tp[mask] - v) ** 2) * bars["volume"][mask]
        variance = deviation_sq_vol.cumsum() / cum_vol
        std = np.sqrt(variance.clip(lower=0))
        upper[mask] = v + n_std * std
        lower[mask] = v - n_std * std

    return vwap, upper, lower


def anchored_vwap(bars: pd.DataFrame, anchor_date: str) -> pd.Series:
    """Compute VWAP anchored to a specific date, running forward from that date.

    Used for swing trading — anchoring to a significant event (swing low,
    gap day, key support break, etc.).

    Args:
        bars: OHLCV DataFrame with DatetimeIndex.
        anchor_date: ISO date string "YYYY-MM-DD". VWAP starts accumulating
            from the first bar on or after this date.

    Returns:
        pd.Series of AVWAP values. Bars before anchor_date contain NaN.

    Example:
        avwap = anchored_vwap(daily_bars, anchor_date="2025-01-06")
        is_above_avwap = float(daily_bars["close"].iloc[-1]) > float(avwap.iloc[-1])
    """
    anchor_ts = pd.Timestamp(anchor_date, tz=bars.index.tz)
    mask = bars.index >= anchor_ts

    tp = _typical_price(bars)
    tp_vol = tp * bars["volume"]

    result = pd.Series(index=bars.index, dtype=float)
    result[:] = np.nan

    cum_tp_vol = tp_vol[mask].cumsum()
    cum_vol = bars["volume"][mask].cumsum().replace(0, np.nan)
    result[mask] = cum_tp_vol / cum_vol
    return result


def anchored_vwap_with_bands(
    bars: pd.DataFrame,
    anchor_date: str,
    n_std: float = 1.0,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Anchored VWAP + standard deviation bands for swing trading context.

    Args:
        bars: OHLCV DataFrame with DatetimeIndex.
        anchor_date: ISO date string for the anchor point.
        n_std: Std deviation multiplier for bands.

    Returns:
        (avwap, upper_band, lower_band).

    Example:
        avwap, upper, lower = anchored_vwap_with_bands(daily_bars, "2025-01-06", n_std=1.0)
    """
    anchor_ts = pd.Timestamp(anchor_date, tz=bars.index.tz)
    mask = bars.index >= anchor_ts

    tp = _typical_price(bars)
    tp_vol = tp * bars["volume"]
    cum_vol = bars["volume"][mask].cumsum().replace(0, np.nan)
    cum_tp_vol = tp_vol[mask].cumsum()

    avwap_vals = cum_tp_vol / cum_vol
    deviation_sq_vol = ((tp[mask] - avwap_vals) ** 2) * bars["volume"][mask]
    variance = deviation_sq_vol.cumsum() / cum_vol
    std = np.sqrt(variance.clip(lower=0))

    avwap = pd.Series(np.nan, index=bars.index, dtype=float)
    upper = pd.Series(np.nan, index=bars.index, dtype=float)
    lower = pd.Series(np.nan, index=bars.index, dtype=float)

    avwap[mask] = avwap_vals
    upper[mask] = avwap_vals + n_std * std
    lower[mask] = avwap_vals - n_std * std

    return avwap, upper, lower


def vwap_trend(vwap: pd.Series, lookback: int = 3) -> str:
    """Classify VWAP slope over the last `lookback` bars.

    Returns:
        "up"   — VWAP has been rising
        "down" — VWAP has been falling
        "flat" — VWAP is relatively flat

    Example:
        trend = vwap_trend(vwap_series, lookback=3)
        if trend == "up":
            # bullish VWAP context — prefer longs
    """
    if len(vwap.dropna()) < lookback + 1:
        return "flat"
    recent = vwap.dropna().iloc[-(lookback + 1):]
    slope = (float(recent.iloc[-1]) - float(recent.iloc[0])) / lookback
    threshold = float(recent.mean()) * 0.0002  # 0.02% of mean price
    if slope > threshold:
        return "up"
    if slope < -threshold:
        return "down"
    return "flat"
