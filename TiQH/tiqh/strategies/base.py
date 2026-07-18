"""Common interface for TiQH strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class Strategy(ABC):
    """
    Base class for signal-generating strategies.

    Subclasses implement `generate_signals`, which must return a Series
    aligned to `data`'s index containing only {-1, 0, 1} (short, flat,
    long). The output feeds directly into `tiqh.backtest.run_backtest`.
    """

    @abstractmethod
    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        """
        Parameters
        ----------
        data:
            OHLCV DataFrame with at least an "close" column (and "high"/
            "low" if the strategy needs them).

        Returns
        -------
        pd.Series of {-1, 0, 1}, indexed like `data`.
        """
        raise NotImplementedError
