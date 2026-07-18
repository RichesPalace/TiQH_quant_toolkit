"""
Vectorized backtesting engine.

Design goals: no lookahead bias by construction (signals are shifted forward
one bar before being applied to returns), explicit transaction-cost
modeling, and a plain-dataclass result object so callers can inspect
intermediate series instead of only a summary dict.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import stats as _stats

__all__ = ["BacktestResult", "run_backtest"]


@dataclass
class BacktestResult:
    """Container for backtest outputs."""

    positions: pd.Series
    strategy_returns: pd.Series
    equity_curve: pd.Series
    turnover: pd.Series
    metrics: dict = field(default_factory=dict)

    def summary(self) -> str:
        lines = ["Backtest summary", "-" * 40]
        for key, value in self.metrics.items():
            if isinstance(value, float):
                lines.append(f"{key:<28}{value: .4f}")
            else:
                lines.append(f"{key:<28}{value}")
        return "\n".join(lines)


def run_backtest(
    prices: pd.Series,
    signals: pd.Series,
    initial_capital: float = 10_000.0,
    transaction_cost_bps: float = 0.0,
    periods_per_year: int = 252,
    risk_free_rate: float = 0.0,
) -> BacktestResult:
    """
    Run a vectorized long/flat/short backtest.

    Parameters
    ----------
    prices:
        Close price series, datetime-indexed.
    signals:
        Target position series aligned to `prices`' index, in
        {-1, 0, 1} (short, flat, long). A signal observed at bar `t` is
        assumed to be actionable only from bar `t+1` onward (it is shifted
        forward automatically) — this is what prevents lookahead bias.
    initial_capital:
        Starting portfolio value.
    transaction_cost_bps:
        Round-trip-agnostic cost charged on every unit of position change,
        in basis points of notional (e.g. 2.0 = 0.02%).
    periods_per_year:
        Used to annualize performance metrics (252 for daily bars, etc.).
    risk_free_rate:
        Annual risk-free rate used in Sharpe/Sortino calculations.

    Returns
    -------
    BacktestResult
    """
    if not prices.index.equals(signals.index):
        raise ValueError("prices and signals must share the same index")
    if not signals.isin([-1, 0, 1]).all():
        raise ValueError("signals must only contain values in {-1, 0, 1}")

    # A signal decided using bar t's close can only be acted on starting
    # bar t+1 -> shift forward to avoid lookahead bias.
    executed_position = signals.shift(1).fillna(0.0)

    asset_returns = prices.pct_change().fillna(0.0)
    gross_returns = executed_position * asset_returns

    position_change = executed_position.diff().abs().fillna(executed_position.abs())
    costs = position_change * (transaction_cost_bps / 10_000.0)

    strategy_returns = gross_returns - costs
    equity_curve = initial_capital * (1.0 + strategy_returns).cumprod()

    metrics = {
        "total_return": equity_curve.iloc[-1] / initial_capital - 1.0,
        "annualized_return": _stats.annualized_return(strategy_returns, periods_per_year),
        "annualized_volatility": _stats.annualized_volatility(strategy_returns, periods_per_year),
        "sharpe_ratio": _stats.sharpe_ratio(strategy_returns, risk_free_rate, periods_per_year),
        "sortino_ratio": _stats.sortino_ratio(strategy_returns, risk_free_rate, periods_per_year),
        "max_drawdown": _stats.max_drawdown(equity_curve),
        "calmar_ratio": _stats.calmar_ratio(strategy_returns, periods_per_year),
        "num_trades": int((position_change > 0).sum()),
        "final_equity": float(equity_curve.iloc[-1]),
    }

    return BacktestResult(
        positions=executed_position,
        strategy_returns=strategy_returns,
        equity_curve=equity_curve,
        turnover=position_change,
        metrics=metrics,
    )
