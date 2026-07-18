"""
TiQH — Twancko Intelligent Quant Hive
=======================================

Open-source quantitative analysis toolkit for forex markets, maintained by
RichesPalace.

Modules
-------
indicators
    Technical indicators (SMA, EMA, RSI, MACD, Bollinger Bands, ATR, etc.)
stats
    Quantitative statistics: returns, risk-adjusted performance ratios,
    drawdown, value-at-risk, mean-reversion diagnostics.
risk
    Position sizing and money-management utilities.
backtest
    Vectorized backtesting engine and performance reporting.
strategies
    Example, ready-to-run trading strategies built on the toolkit.
"""

from importlib.metadata import version, PackageNotFoundError

try:
    __version__ = version("tiqh")
except PackageNotFoundError:  # pragma: no cover - local/dev install
    __version__ = "0.1.0"

__all__ = ["__version__"]
