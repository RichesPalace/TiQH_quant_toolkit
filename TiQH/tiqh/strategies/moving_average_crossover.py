"""Classic dual moving-average crossover trend-following strategy."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..indicators import sma
from .base import Strategy

__all__ = ["MovingAverageCrossover"]


class MovingAverageCrossover(Strategy):
    """
    Long when the fast SMA is above the slow SMA, short when below.

    Parameters
    ----------
    fast_window, slow_window:
        Lookback windows for the two moving averages. `fast_window` must be
        strictly less than `slow_window`.
    allow_short:
        If False, the strategy only ever takes long or flat positions
        (0 instead of -1 when the fast average is below the slow average).
    """

    def __init__(self, fast_window: int = 20, slow_window: int = 50, allow_short: bool = True):
        if fast_window >= slow_window:
            raise ValueError("fast_window must be < slow_window")
        self.fast_window = fast_window
        self.slow_window = slow_window
        self.allow_short = allow_short

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        close = data["close"]
        fast = sma(close, self.fast_window)
        slow = sma(close, self.slow_window)

        long_condition = fast > slow
        short_condition = fast < slow

        signal = pd.Series(0.0, index=close.index)
        signal[long_condition] = 1.0
        if self.allow_short:
            signal[short_condition] = -1.0

        # No signal until both averages are defined.
        signal[fast.isna() | slow.isna()] = 0.0
        return signal
