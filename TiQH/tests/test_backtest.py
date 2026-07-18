import numpy as np
import pandas as pd
import pytest

from tiqh.backtest import run_backtest
from tiqh.data import generate_synthetic_ohlcv
from tiqh.strategies import MovingAverageCrossover, MeanReversionZScore, MomentumRateOfChange


def test_run_backtest_rejects_mismatched_index():
    prices = pd.Series([1, 2, 3], index=pd.date_range("2024-01-01", periods=3))
    signals = pd.Series([0, 1, 1], index=pd.date_range("2024-02-01", periods=3))
    with pytest.raises(ValueError):
        run_backtest(prices, signals)


def test_run_backtest_rejects_invalid_signal_values():
    idx = pd.date_range("2024-01-01", periods=3)
    prices = pd.Series([1, 2, 3], index=idx)
    signals = pd.Series([0, 2, 1], index=idx)
    with pytest.raises(ValueError):
        run_backtest(prices, signals)


def test_no_lookahead_flat_signal_yields_flat_equity():
    idx = pd.date_range("2024-01-01", periods=50, freq="D")
    prices = pd.Series(np.linspace(1.0, 2.0, 50), index=idx)
    signals = pd.Series(0, index=idx)  # always flat
    result = run_backtest(prices, signals, initial_capital=1000.0)
    assert (result.equity_curve == 1000.0).all()


def test_always_long_matches_buy_and_hold_minus_costs():
    idx = pd.date_range("2024-01-01", periods=50, freq="D")
    prices = pd.Series(np.linspace(1.0, 1.5, 50), index=idx)
    signals = pd.Series(1, index=idx)
    result = run_backtest(prices, signals, initial_capital=1000.0, transaction_cost_bps=0.0)
    # position is flat only on bar 0 (before any return has occurred), so an
    # always-long signal captures the full buy-and-hold return from bar 0.
    buy_hold = prices.iloc[-1] / prices.iloc[0]
    assert result.equity_curve.iloc[-1] == pytest.approx(1000.0 * buy_hold, rel=1e-9)


def test_transaction_costs_reduce_returns():
    idx = pd.date_range("2024-01-01", periods=50, freq="D")
    rng = np.random.default_rng(7)
    prices = pd.Series(1.0 + np.cumsum(rng.normal(0, 0.01, 50)), index=idx)
    # alternate long/flat to generate turnover
    signals = pd.Series(np.tile([1, 0], 25), index=idx)
    no_cost = run_backtest(prices, signals, transaction_cost_bps=0.0)
    with_cost = run_backtest(prices, signals, transaction_cost_bps=50.0)
    assert with_cost.equity_curve.iloc[-1] <= no_cost.equity_curve.iloc[-1]


def test_metrics_keys_present():
    idx = pd.date_range("2024-01-01", periods=100, freq="D")
    rng = np.random.default_rng(8)
    prices = pd.Series(1.0 + np.cumsum(rng.normal(0.0005, 0.01, 100)), index=idx)
    signals = pd.Series(1, index=idx)
    result = run_backtest(prices, signals)
    expected_keys = {
        "total_return", "annualized_return", "annualized_volatility",
        "sharpe_ratio", "sortino_ratio", "max_drawdown", "calmar_ratio",
        "num_trades", "final_equity",
    }
    assert expected_keys.issubset(result.metrics.keys())
    assert "Backtest summary" in result.summary()


@pytest.mark.parametrize(
    "strategy_cls,kwargs",
    [
        (MovingAverageCrossover, dict(fast_window=5, slow_window=20)),
        (MeanReversionZScore, dict(window=10, entry_z=1.5, exit_z=0.25)),
        (MomentumRateOfChange, dict(lookback=10)),
    ],
)
def test_strategies_produce_valid_signals_and_backtest_end_to_end(strategy_cls, kwargs):
    data = generate_synthetic_ohlcv(n_periods=300, seed=42)
    strategy = strategy_cls(**kwargs)
    signals = strategy.generate_signals(data)

    assert signals.index.equals(data.index)
    assert signals.isin([-1.0, 0.0, 1.0]).all()

    result = run_backtest(data["close"], signals, transaction_cost_bps=1.0)
    assert len(result.equity_curve) == len(data)
    assert np.isfinite(result.equity_curve.iloc[-1])
    assert result.equity_curve.iloc[-1] > 0
