"""
Lightweight data loading and synthetic data utilities.

TiQH does not bundle a market-data vendor integration (so it has no API-key
dependency), but this module standardizes how OHLCV data is loaded and
gives you a reproducible synthetic generator for testing strategies and
tutorials without any external data source.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["load_ohlcv_csv", "generate_synthetic_ohlcv"]

REQUIRED_COLUMNS = ("open", "high", "low", "close", "volume")


def load_ohlcv_csv(
    path: str,
    date_column: str = "date",
    tz: str | None = None,
) -> pd.DataFrame:
    """
    Load an OHLCV CSV file into a DataFrame indexed by datetime.

    The file must have columns: `date_column`, "open", "high", "low",
    "close", "volume" (case-insensitive; matched after lower-casing).

    Raises
    ------
    ValueError
        If any required column is missing.
    """
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]

    if date_column.lower() not in df.columns:
        raise ValueError(f"missing date column '{date_column}' in {path}")
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV at {path} is missing required columns: {missing}")

    df[date_column.lower()] = pd.to_datetime(df[date_column.lower()])
    df = df.set_index(date_column.lower()).sort_index()
    if tz:
        df = df.tz_localize(tz) if df.index.tz is None else df.tz_convert(tz)

    return df[list(REQUIRED_COLUMNS)]


def generate_synthetic_ohlcv(
    n_periods: int = 1000,
    start_price: float = 1.1000,
    annual_drift: float = 0.0,
    annual_vol: float = 0.08,
    periods_per_year: int = 252,
    freq: str = "D",
    seed: int | None = 42,
) -> pd.DataFrame:
    """
    Generate a reproducible synthetic OHLCV series via geometric Brownian
    motion, for backtesting and examples when real market data is not
    available.

    This is a convenience utility for demos/tests only — it is not a
    substitute for real market data in production research.
    """
    if n_periods < 2:
        raise ValueError("n_periods must be >= 2")

    rng = np.random.default_rng(seed)
    dt = 1.0 / periods_per_year
    drift = (annual_drift - 0.5 * annual_vol**2) * dt
    shock = annual_vol * np.sqrt(dt) * rng.standard_normal(n_periods)
    log_returns = drift + shock
    close = start_price * np.exp(np.cumsum(log_returns))
    close = np.insert(close, 0, start_price)[:n_periods]

    # Derive plausible open/high/low around each close using small
    # intra-period noise, and a lognormal-ish volume series.
    intraperiod_noise = annual_vol * np.sqrt(dt) * 0.5
    open_ = np.roll(close, 1)
    open_[0] = start_price
    high = np.maximum(open_, close) * (
        1 + np.abs(rng.standard_normal(n_periods)) * intraperiod_noise
    )
    low = np.minimum(open_, close) * (
        1 - np.abs(rng.standard_normal(n_periods)) * intraperiod_noise
    )
    volume = rng.lognormal(mean=10, sigma=0.5, size=n_periods)

    index = pd.date_range(end=pd.Timestamp.today().normalize(), periods=n_periods, freq=freq)

    return pd.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        },
        index=index,
    )
