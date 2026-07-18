"""Simple rate-of-change momentum / trend-following strategy."""

from __future__ import annotations

import pandas as pd

from .base import Strategy

__all__ = ["MomentumRateOfChange"]


class MomentumRateOfChange(Strategy):
    """
    Long when trailing return over `lookback` periods is positive, short
    when negative.

    Parameters
    ----------
    lookback:
        Number of periods over which to measure the rate of change.
    threshold:
        Minimum absolute rate of change required to take a position
        (a dead-zone to reduce whipsaws near zero).
    allow_short:
        If False, only takes long or flat positions.
    """

    def __init__(self, lookback: int = 10, threshold: float = 0.0, allow_short: bool = True):
        if lookback < 1:
            raise ValueError("lookback must be >= 1")
        if threshold < 0:
            raise ValueError("threshold must be >= 0")
        self.lookback = lookback
        self.threshold = threshold
        self.allow_short = allow_short

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        close = data["close"]
        roc = close.pct_change(periods=self.lookback)

        signal = pd.Series(0.0, index=close.index)
        signal[roc > self.threshold] = 1.0
        if self.allow_short:
            signal[roc < -self.threshold] = -1.0
        signal[roc.isna()] = 0.0
        return signal
