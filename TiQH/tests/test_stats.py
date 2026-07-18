import numpy as np
import pandas as pd
import pytest

from tiqh import stats


def test_simple_and_log_returns_consistency():
    prices = pd.Series([100.0, 110.0, 121.0, 108.9])
    simple = stats.simple_returns(prices)
    log = stats.log_returns(prices)
    # log(1+r) == log return
    np.testing.assert_allclose(
        np.log1p(simple.dropna().values), log.dropna().values, rtol=1e-10
    )


def test_annualized_return_known_case():
    # 1% every day for 252 days should compound to (1.01)^252 - 1 annualized
    returns = pd.Series([0.01] * 252)
    result = stats.annualized_return(returns, periods_per_year=252)
    assert result == pytest.approx((1.01**252) - 1.0, rel=1e-9)


def test_annualized_volatility_scales_with_sqrt_time():
    rng = np.random.default_rng(1)
    returns = pd.Series(rng.normal(0, 0.01, size=252))
    vol = stats.annualized_volatility(returns, periods_per_year=252)
    assert vol == pytest.approx(returns.std(ddof=1) * np.sqrt(252))


def test_sharpe_ratio_zero_vol_is_nan():
    returns = pd.Series([0.01] * 10)
    assert np.isnan(stats.sharpe_ratio(returns))


def test_sharpe_ratio_positive_for_upward_drift():
    rng = np.random.default_rng(2)
    returns = pd.Series(rng.normal(0.001, 0.01, size=500))
    sharpe = stats.sharpe_ratio(returns, risk_free_rate=0.0)
    assert sharpe > 0


def test_max_drawdown_known_case():
    equity = pd.Series([100, 120, 90, 95, 130, 80])
    # peak 120 -> trough 90 = -25%; peak 130 -> trough 80 = -38.46%
    mdd = stats.max_drawdown(equity)
    assert mdd == pytest.approx(80 / 130 - 1.0)


def test_max_drawdown_monotonic_increase_is_zero():
    equity = pd.Series([100, 105, 110, 120])
    assert stats.max_drawdown(equity) == 0.0


def test_value_at_risk_matches_quantile():
    returns = pd.Series(np.linspace(-0.05, 0.05, 101))
    var_95 = stats.value_at_risk(returns, confidence=0.95)
    expected = -np.quantile(returns, 0.05)
    assert var_95 == pytest.approx(expected)


def test_conditional_var_is_at_least_var():
    rng = np.random.default_rng(3)
    returns = pd.Series(rng.normal(0, 0.02, size=1000))
    var = stats.value_at_risk(returns, 0.95)
    cvar = stats.conditional_value_at_risk(returns, 0.95)
    assert cvar >= var


def test_rolling_zscore_mean_reverting_series():
    idx = pd.date_range("2024-01-01", periods=50, freq="D")
    s = pd.Series(np.sin(np.linspace(0, 10, 50)), index=idx)
    z = stats.rolling_zscore(s, window=10)
    valid = z.dropna()
    assert abs(valid.mean()) < 1.0  # roughly centered


def test_half_life_mean_reversion_detects_reverting_series():
    rng = np.random.default_rng(4)
    n = 2000
    x = np.zeros(n)
    theta = 0.05  # mean reversion speed
    for t in range(1, n):
        x[t] = x[t - 1] - theta * x[t - 1] + rng.normal(0, 1)
    series = pd.Series(x)
    half_life = stats.half_life_mean_reversion(series)
    expected = -np.log(2) / -theta * -1  # sanity: should be positive and finite
    assert half_life > 0
    assert half_life < 200  # reasonable range for theta=0.05


def test_half_life_returns_inf_for_trending_series():
    series = pd.Series(np.arange(1, 101, dtype=float))
    half_life = stats.half_life_mean_reversion(series)
    assert half_life == float("inf")


def test_correlation_matrix_diagonal_is_one():
    df = pd.DataFrame(
        {
            "EURUSD": np.random.default_rng(5).normal(0, 0.01, 200),
            "GBPUSD": np.random.default_rng(6).normal(0, 0.01, 200),
        }
    )
    corr = stats.correlation_matrix(df)
    assert corr.loc["EURUSD", "EURUSD"] == pytest.approx(1.0)
    assert corr.loc["GBPUSD", "GBPUSD"] == pytest.approx(1.0)
