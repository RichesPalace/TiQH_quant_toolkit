"""Z-score based mean-reversion strategy."""

from __future__ import annotations

import pandas as pd

from ..stats import rolling_zscore
from .base import Strategy

__all__ = ["MeanReversionZScore"]


class MeanReversionZScore(Strategy):
    """
    Fade extreme moves: short when the rolling z-score of price is above
    `entry_z`, long when below `-entry_z`, and flatten once it reverts
    inside `exit_z`.

    Parameters
    ----------
    window:
        Rolling window for mean/std used in the z-score.
    entry_z:
        Absolute z-score threshold to open a position.
    exit_z:
        Absolute z-score threshold (must be <= entry_z) at which an open
        position is closed.
    """

    def __init__(self, window: int = 20, entry_z: float = 2.0, exit_z: float = 0.5):
        if exit_z > entry_z:
            raise ValueError("exit_z must be <= entry_z")
        self.window = window
        self.entry_z = entry_z
        self.exit_z = exit_z

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        close = data["close"]
        z = rolling_zscore(close, self.window)

        signal = pd.Series(0.0, index=close.index)
        position = 0.0
        z_values = z.to_numpy()
        out = signal.to_numpy()

        for i in range(len(z_values)):
            zi = z_values[i]
            if pd.isna(zi):
                out[i] = 0.0
                position = 0.0
                continue
            if position == 0.0:
                if zi >= self.entry_z:
                    position = -1.0
                elif zi <= -self.entry_z:
                    position = 1.0
            else:
                if abs(zi) <= self.exit_z:
                    position = 0.0
            out[i] = position

        return pd.Series(out, index=close.index)
