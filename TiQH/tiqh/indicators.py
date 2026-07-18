"""
Technical indicators for price time series.

All functions accept and return :class:`pandas.Series` (or a
:class:`pandas.DataFrame` for multi-column outputs) indexed the same way as
the input, so they can be assigned straight back onto an OHLCV DataFrame:

>>> df["rsi_14"] = rsi(df["close"], period=14)

Warm-up periods are left as ``NaN`` rather than silently backfilled, so
downstream code (backtests especially) does not accidentally trade on
undefined values.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "sma",
    "ema",
    "rsi",
    "macd",
    "bollinger_bands",
    "true_range",
    "atr",
    "stochastic_oscillator",
    "adx",
]


def _validate_series(series: pd.Series, name: str = "series") -> pd.Series:
    if not isinstance(series, pd.Series):
        raise TypeError(f"{name} must be a pandas Series, got {type(series)!r}")
    if series.empty:
        raise ValueError(f"{name} must not be empty")
    return series


def sma(series: pd.Series, window: int) -> pd.Series:
    """Simple moving average over `window` periods."""
    _validate_series(series)
    if window < 1:
        raise ValueError("window must be >= 1")
    return series.rolling(window=window, min_periods=window).mean()


def ema(series: pd.Series, span: int) -> pd.Series:
    """Exponential moving average with the given span."""
    _validate_series(series)
    if span < 1:
        raise ValueError("span must be >= 1")
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """
    Relative Strength Index (Wilder's smoothing method).

    Returns values in [0, 100]. The first `period` values are NaN.
    """
    _validate_series(series)
    if period < 1:
        raise ValueError("period must be >= 1")

    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    # Wilder's smoothing is an EMA with alpha = 1/period
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    result = 100.0 - (100.0 / (1.0 + rs))
    # Where avg_loss is 0 and avg_gain > 0, RSI is 100 (no losses at all)
    result = result.where(~((avg_loss == 0) & (avg_gain > 0)), 100.0)
    # Where both are 0 (flat price), RSI is conventionally 50
    result = result.where(~((avg_loss == 0) & (avg_gain == 0)), 50.0)
    result.iloc[:period] = np.nan
    return result


def macd(
    series: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> pd.DataFrame:
    """
    Moving Average Convergence Divergence.

    Returns a DataFrame with columns ``macd``, ``signal``, ``histogram``.
    """
    _validate_series(series)
    if fast >= slow:
        raise ValueError("fast period must be shorter than slow period")

    fast_ema = ema(series, span=fast)
    slow_ema = ema(series, span=slow)
    macd_line = fast_ema - slow_ema
    signal_line = macd_line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    histogram = macd_line - signal_line

    return pd.DataFrame(
        {"macd": macd_line, "signal": signal_line, "histogram": histogram}
    )


def bollinger_bands(
    series: pd.Series, window: int = 20, num_std: float = 2.0
) -> pd.DataFrame:
    """
    Bollinger Bands.

    Returns a DataFrame with columns ``mid``, ``upper``, ``lower``.
    """
    _validate_series(series)
    mid = sma(series, window)
    std = series.rolling(window=window, min_periods=window).std(ddof=0)
    upper = mid + num_std * std
    lower = mid - num_std * std
    return pd.DataFrame({"mid": mid, "upper": upper, "lower": lower})


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """True range of a single bar, per Wilder."""
    prev_close = close.shift(1)
    ranges = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    )
    return ranges.max(axis=1)


def atr(
    high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14
) -> pd.Series:
    """Average True Range (Wilder's smoothing)."""
    tr = true_range(high, low, close)
    return tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()


def stochastic_oscillator(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    k_period: int = 14,
    d_period: int = 3,
) -> pd.DataFrame:
    """
    Stochastic oscillator. Returns a DataFrame with columns ``%K`` and ``%D``.
    """
    lowest_low = low.rolling(window=k_period, min_periods=k_period).min()
    highest_high = high.rolling(window=k_period, min_periods=k_period).max()
    denom = (highest_high - lowest_low).replace(0.0, np.nan)
    percent_k = 100.0 * (close - lowest_low) / denom
    percent_d = percent_k.rolling(window=d_period, min_periods=d_period).mean()
    return pd.DataFrame({"%K": percent_k, "%D": percent_d})


def adx(
    high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14
) -> pd.Series:
    """Average Directional Index (trend strength, 0-100)."""
    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0), up_move, 0.0),
        index=high.index,
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0), down_move, 0.0),
        index=high.index,
    )

    tr = true_range(high, low, close)
    atr_ = tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()

    plus_di = 100.0 * (
        plus_dm.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
        / atr_.replace(0.0, np.nan)
    )
    minus_di = 100.0 * (
        minus_dm.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
        / atr_.replace(0.0, np.nan)
    )

    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    return dx.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
