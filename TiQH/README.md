# TiQH

**Twancko Intelligent Quant Hive** — an open-source quantitative analysis toolkit for forex markets, maintained by [RichesPalace](https://github.com/RichesPalace).

TiQH provides tested, dependency-light building blocks for forex quant research: technical indicators, performance/risk statistics, position-sizing tools, a vectorized backtesting engine, and a small set of example strategies — all installable as a normal Python package.

## Installation

```bash
pip install git+https://github.com/RichesPalace/TiQH.git
```

Or, for local development:

```bash
git clone https://github.com/RichesPalace/TiQH.git
cd TiQH
pip install -e ".[dev]"
```

Requires Python 3.9+. Core dependencies: `numpy`, `pandas`, `scipy`.

## Quickstart

```python
from tiqh.data import generate_synthetic_ohlcv
from tiqh.strategies import MovingAverageCrossover
from tiqh.backtest import run_backtest

# Swap this for your own OHLCV data (see tiqh.data.load_ohlcv_csv)
data = generate_synthetic_ohlcv(n_periods=750, seed=42)

strategy = MovingAverageCrossover(fast_window=20, slow_window=50)
signals = strategy.generate_signals(data)

result = run_backtest(data["close"], signals, transaction_cost_bps=2.0)
print(result.summary())
```

Run the full walkthrough (indicators, three strategies, risk sizing) with:

```bash
python examples/quickstart.py
```

## What's included

**`tiqh.indicators`** — `sma`, `ema`, `rsi`, `macd`, `bollinger_bands`, `atr`, `stochastic_oscillator`, `adx`. All operate on plain `pandas` Series/DataFrames and leave warm-up periods as `NaN` rather than silently backfilling them.

**`tiqh.stats`** — `simple_returns`, `log_returns`, `annualized_return`, `annualized_volatility`, `sharpe_ratio`, `sortino_ratio`, `max_drawdown`, `calmar_ratio`, `value_at_risk`, `conditional_value_at_risk`, `rolling_zscore`, `half_life_mean_reversion`, `correlation_matrix`.

**`tiqh.risk`** — `pip_size`, `pip_value`, `position_size_fixed_fractional`, `kelly_fraction`, `max_position_size` — standard retail-forex money-management math.

**`tiqh.backtest`** — `run_backtest(prices, signals, ...)`: a vectorized backtester that shifts signals forward one bar by construction (no lookahead bias), models transaction costs in basis points, and returns a `BacktestResult` with the equity curve, per-bar returns, turnover, and a metrics dict (Sharpe, Sortino, max drawdown, Calmar, etc.).

**`tiqh.strategies`** — ready-to-run examples built on the toolkit: `MovingAverageCrossover`, `MeanReversionZScore`, `MomentumRateOfChange`. Each implements the small `Strategy` interface (`generate_signals(data) -> pd.Series` of `{-1, 0, 1}`), so writing your own strategy means implementing one method.

**`tiqh.data`** — `load_ohlcv_csv` for your own CSV data, and `generate_synthetic_ohlcv` (a seeded GBM generator) so examples and tests run without any market-data subscription.

## Using your own data

```python
from tiqh.data import load_ohlcv_csv

data = load_ohlcv_csv("EURUSD_daily.csv", date_column="date")
# expects columns: date, open, high, low, close, volume
```

## Writing a custom strategy

```python
import pandas as pd
from tiqh.strategies.base import Strategy
from tiqh.indicators import rsi

class RsiReversal(Strategy):
    def __init__(self, period=14, oversold=30, overbought=70):
        self.period, self.oversold, self.overbought = period, oversold, overbought

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        r = rsi(data["close"], self.period)
        signal = pd.Series(0.0, index=data.index)
        signal[r < self.oversold] = 1.0
        signal[r > self.overbought] = -1.0
        return signal
```

## Testing

The project ships with a full `pytest` suite (44 tests covering indicators, statistics, risk math, and end-to-end strategy backtests):

```bash
pip install -e ".[dev]"
pytest -v
```

Continuous integration (`.github/workflows/ci.yml`) runs this suite on Python 3.9–3.12 on every push and pull request.

## Repository layout

```
tiqh/                  installable package
├── data.py            CSV loading + synthetic OHLCV generator
├── indicators.py       technical indicators
├── stats.py             returns, risk-adjusted performance, VaR, mean-reversion diagnostics
├── risk.py              position sizing and money management
├── backtest.py          vectorized backtest engine
└── strategies/           example strategies (MA crossover, mean reversion, momentum)
tests/                  pytest suite
examples/               runnable quickstart script
research/               notes and writeups on quant research ideas
notebooks/              exploratory Jupyter notebooks
docs/                   additional documentation
```

## Contributing

Contributions are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md).

## Disclaimer

TiQH is for research and educational purposes only. Nothing in this repository constitutes financial or investment advice. Forex trading involves substantial risk of loss, and past backtest performance does not guarantee future results.

## License

Released under the [MIT License](LICENSE).

---

An open-source project by **TiQH**, part of **RichesPalace**.
