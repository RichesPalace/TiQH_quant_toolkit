"""Example, ready-to-run strategies built on the TiQH toolkit."""

from .base import Strategy
from .moving_average_crossover import MovingAverageCrossover
from .mean_reversion import MeanReversionZScore
from .momentum import MomentumRateOfChange

__all__ = [
    "Strategy",
    "MovingAverageCrossover",
    "MeanReversionZScore",
    "MomentumRateOfChange",
]
