import numpy as np
import pandas as pd
import pytest

from tiqh import indicators as ind


@pytest.fixture
def close():
    idx = pd.date_range("2024-01-01", periods=100, freq="D")
    rng = np.random.default_rng(0)
    prices = 1.10 + np.cumsum(rng.normal(0, 0.001, size=100))
    return pd.Series(prices, index=idx, name="close")


def test_sma_matches_manual_rolling_mean(close):
    result = ind.sma(close, window=5)
    expected = close.rolling(5).mean()
    pd.testing.assert_series_equal(result, expected, check_names=False)


def test_sma_warmup_is_nan(close):
    result = ind.sma(close, window=10)
    assert result.iloc[:9].isna().all()
    assert result.iloc[9:].notna().all()


def test_ema_reacts_faster_than_sma_to_step(close):
    # constant series with a step change - EMA should move further than
    # SMA immediately after the step given equal lookback.
    idx = pd.date_range("2024-01-01", periods=30, freq="D")
    s = pd.Series([1.0] * 15 + [2.0] * 15, index=idx)
    sma_v = ind.sma(s, window=10)
    ema_v = ind.ema(s, span=10)
    step_point = 16  # a few bars after the step
    assert ema_v.iloc[step_point] > sma_v.iloc[step_point]


def test_rsi_bounds(close):
    result = ind.rsi(close, period=14)
    valid = result.dropna()
    assert (valid >= 0).all() and (valid <= 100).all()


def test_rsi_all_gains_is_100():
    idx = pd.date_range("2024-01-01", periods=20, freq="D")
    s = pd.Series(np.arange(1, 21, dtype=float), index=idx)  # strictly increasing
    result = ind.rsi(s, period=14)
    assert result.iloc[-1] == pytest.approx(100.0)


def test_macd_columns_and_relationship(close):
    result = ind.macd(close, fast=12, slow=26, signal=9)
    assert list(result.columns) == ["macd", "signal", "histogram"]
    valid = result.dropna()
    np.testing.assert_allclose(
        valid["histogram"].values, (valid["macd"] - valid["signal"]).values
    )


def test_macd_rejects_bad_periods(close):
    with pytest.raises(ValueError):
        ind.macd(close, fast=26, slow=12)


def test_bollinger_bands_ordering(close):
    bands = ind.bollinger_bands(close, window=20, num_std=2.0)
    valid = bands.dropna()
    assert (valid["upper"] >= valid["mid"]).all()
    assert (valid["mid"] >= valid["lower"]).all()


def test_atr_non_negative(close):
    high = close + 0.001
    low = close - 0.001
    result = ind.atr(high, low, close, period=14)
    assert (result.dropna() >= 0).all()


def test_stochastic_oscillator_bounds(close):
    high = close + 0.002
    low = close - 0.002
    result = ind.stochastic_oscillator(high, low, close, k_period=14, d_period=3)
    valid = result.dropna()
    assert (valid["%K"] >= 0).all() and (valid["%K"] <= 100).all()
    assert (valid["%D"] >= 0).all() and (valid["%D"] <= 100).all()


def test_adx_bounds(close):
    high = close + 0.002
    low = close - 0.002
    result = ind.adx(high, low, close, period=14)
    valid = result.dropna()
    assert (valid >= 0).all() and (valid <= 100).all()


def test_validate_series_rejects_non_series():
    with pytest.raises(TypeError):
        ind.sma([1, 2, 3], window=2)
