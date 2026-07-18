"""
Quantitative statistics for return series and equity curves.

Convention: functions taking `returns` expect periodic simple returns
(e.g. daily), not prices and not log returns, unless the function name says
otherwise. Use `simple_returns` / `log_returns` to derive them from a price
series.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "simple_returns",
    "log_returns",
    "annualized_return",
    "annualized_volatility",
    "sharpe_ratio",
    "sortino_ratio",
    "max_drawdown",
    "calmar_ratio",
    "value_at_risk",
    "conditional_value_at_risk",
    "rolling_zscore",
    "half_life_mean_reversion",
    "correlation_matrix",
]


def simple_returns(prices: pd.Series) -> pd.Series:
    """Period-over-period simple returns: (p_t / p_{t-1}) - 1."""
    return prices.pct_change()


def log_returns(prices: pd.Series) -> pd.Series:
    """Period-over-period log returns: ln(p_t / p_{t-1})."""
    return np.log(prices / prices.shift(1))


def annualized_return(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Compounded annualized return from a periodic simple-return series."""
    returns = returns.dropna()
    if returns.empty:
        return float("nan")
    growth = (1.0 + returns).prod()
    n_periods = len(returns)
    return growth ** (periods_per_year / n_periods) - 1.0


def annualized_volatility(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Annualized standard deviation of periodic returns."""
    returns = returns.dropna()
    if returns.empty:
        return float("nan")
    return returns.std(ddof=1) * np.sqrt(periods_per_year)


def sharpe_ratio(
    returns: pd.Series,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> float:
    """
    Annualized Sharpe ratio.

    `risk_free_rate` is an *annual* rate; it is converted to a per-period
    rate internally before being subtracted from returns.
    """
    returns = returns.dropna()
    if returns.empty:
        return float("nan")
    period_rf = (1.0 + risk_free_rate) ** (1.0 / periods_per_year) - 1.0
    excess = returns - period_rf
    excess_std = excess.std(ddof=1)
    if not np.isfinite(excess_std) or np.isclose(excess_std, 0.0, atol=1e-12):
        return float("nan")
    return (excess.mean() / excess_std) * np.sqrt(periods_per_year)


def sortino_ratio(
    returns: pd.Series,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> float:
    """Annualized Sortino ratio (downside deviation only)."""
    returns = returns.dropna()
    if returns.empty:
        return float("nan")
    period_rf = (1.0 + risk_free_rate) ** (1.0 / periods_per_year) - 1.0
    excess = returns - period_rf
    downside = excess[excess < 0]
    downside_std = downside.std(ddof=1) if len(downside) > 1 else 0.0
    if not downside_std or np.isclose(downside_std, 0.0, atol=1e-12):
        return float("nan")
    return (excess.mean() / downside_std) * np.sqrt(periods_per_year)


def max_drawdown(equity_curve: pd.Series) -> float:
    """
    Maximum drawdown of an equity/price curve, expressed as a negative
    fraction (e.g. -0.25 for a 25% drawdown).
    """
    equity_curve = equity_curve.dropna()
    if equity_curve.empty:
        return float("nan")
    running_max = equity_curve.cummax()
    drawdown = equity_curve / running_max - 1.0
    return drawdown.min()


def calmar_ratio(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Annualized return divided by the absolute max drawdown of its equity curve."""
    returns = returns.dropna()
    if returns.empty:
        return float("nan")
    equity_curve = (1.0 + returns).cumprod()
    mdd = max_drawdown(equity_curve)
    if not mdd:
        return float("nan")
    return annualized_return(returns, periods_per_year) / abs(mdd)


def value_at_risk(returns: pd.Series, confidence: float = 0.95) -> float:
    """
    Historical (non-parametric) Value at Risk at the given confidence level.

    Returned as a positive number representing the loss magnitude (e.g. 0.03
    means a 3% loss at that confidence level).
    """
    returns = returns.dropna()
    if returns.empty:
        return float("nan")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")
    quantile = 1.0 - confidence
    return -np.quantile(returns, quantile)


def conditional_value_at_risk(returns: pd.Series, confidence: float = 0.95) -> float:
    """
    Historical Conditional VaR (Expected Shortfall): the average loss in the
    worst `1 - confidence` fraction of periods. Returned as a positive
    number.
    """
    returns = returns.dropna()
    if returns.empty:
        return float("nan")
    var = value_at_risk(returns, confidence)
    tail = returns[returns <= -var]
    if tail.empty:
        return var
    return -tail.mean()


def rolling_zscore(series: pd.Series, window: int) -> pd.Series:
    """Rolling z-score: (x - rolling_mean) / rolling_std."""
    mean = series.rolling(window=window, min_periods=window).mean()
    std = series.rolling(window=window, min_periods=window).std(ddof=0)
    return (series - mean) / std.replace(0.0, np.nan)


def half_life_mean_reversion(series: pd.Series) -> float:
    """
    Estimate the half-life of mean reversion for a series assumed to follow
    an Ornstein-Uhlenbeck-like process, via the discrete analogue:

        delta_x_t = lambda * x_{t-1} + epsilon_t

    fit by ordinary least squares, where half-life = -ln(2) / lambda.

    Returns `np.inf` if the series shows no mean-reverting tendency
    (lambda >= 0).
    """
    series = series.dropna()
    if len(series) < 3:
        raise ValueError("series must have at least 3 observations")

    x_lag = series.shift(1).dropna()
    delta = series.diff().dropna()
    x_lag = x_lag.loc[delta.index]

    A = np.vstack([x_lag.values, np.ones(len(x_lag))]).T
    lam, _intercept = np.linalg.lstsq(A, delta.values, rcond=None)[0]

    if lam >= 0:
        return float("inf")
    return float(-np.log(2) / lam)


def correlation_matrix(df: pd.DataFrame, method: str = "pearson") -> pd.DataFrame:
    """Pairwise correlation matrix of columns in `df` (e.g. currency pair returns)."""
    if method not in ("pearson", "spearman", "kendall"):
        raise ValueError("method must be one of 'pearson', 'spearman', 'kendall'")
    return df.corr(method=method)
