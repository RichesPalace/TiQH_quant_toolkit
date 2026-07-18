"""
TiQH quickstart.

Generates synthetic forex data, computes a few indicators, runs three
example strategies through the backtester, and prints a performance
comparison. Uses only synthetic data, so it runs with zero external
dependencies or API keys — a good smoke test that your install works.

Run with:  python examples/quickstart.py
"""

from __future__ import annotations

import pandas as pd

from tiqh.data import generate_synthetic_ohlcv
from tiqh.indicators import sma, rsi, macd, bollinger_bands
from tiqh.backtest import run_backtest
from tiqh.risk import pip_value, position_size_fixed_fractional, kelly_fraction
from tiqh.strategies import (
    MovingAverageCrossover,
    MeanReversionZScore,
    MomentumRateOfChange,
)


def main() -> None:
    pd.set_option("display.width", 100)

    print("=" * 60)
    print("TiQH quickstart — synthetic EURUSD-style daily data")
    print("=" * 60)

    data = generate_synthetic_ohlcv(
        n_periods=750, start_price=1.1000, annual_vol=0.08, seed=42
    )
    print(f"\nGenerated {len(data)} synthetic daily bars.")
    print(data.tail())

    # --- Indicators -------------------------------------------------
    close = data["close"]
    data["sma_20"] = sma(close, 20)
    data["rsi_14"] = rsi(close, 14)
    macd_df = macd(close)
    bands = bollinger_bands(close, window=20, num_std=2.0)

    print("\nLatest indicator values:")
    print(
        pd.DataFrame(
            {
                "close": close.iloc[-1:],
                "sma_20": data["sma_20"].iloc[-1:],
                "rsi_14": data["rsi_14"].iloc[-1:],
                "macd": macd_df["macd"].iloc[-1:],
                "bb_upper": bands["upper"].iloc[-1:],
                "bb_lower": bands["lower"].iloc[-1:],
            }
        )
    )

    # --- Strategies & backtests --------------------------------------
    strategies = {
        "MA Crossover (20/50)": MovingAverageCrossover(fast_window=20, slow_window=50),
        "Mean Reversion (z-score)": MeanReversionZScore(window=20, entry_z=2.0, exit_z=0.5),
        "Momentum (10-day RoC)": MomentumRateOfChange(lookback=10),
    }

    print("\n" + "=" * 60)
    print("Strategy comparison (transaction cost: 2 bps per position change)")
    print("=" * 60)

    rows = []
    for name, strategy in strategies.items():
        signals = strategy.generate_signals(data)
        result = run_backtest(
            close, signals, initial_capital=10_000.0, transaction_cost_bps=2.0
        )
        rows.append(
            {
                "strategy": name,
                "total_return": f"{result.metrics['total_return']:.2%}",
                "sharpe": f"{result.metrics['sharpe_ratio']:.2f}",
                "max_drawdown": f"{result.metrics['max_drawdown']:.2%}",
                "num_trades": result.metrics["num_trades"],
            }
        )

    print(pd.DataFrame(rows).to_string(index=False))

    # --- Risk / money management --------------------------------------
    print("\n" + "=" * 60)
    print("Risk management example")
    print("=" * 60)

    pip_val = pip_value("EURUSD", lot_size=1.0)
    size = position_size_fixed_fractional(
        account_balance=10_000, risk_pct=0.01, stop_loss_pips=30, pip_value_per_lot=pip_val
    )
    kelly = kelly_fraction(win_rate=0.55, win_loss_ratio=1.2)

    print(f"Pip value (1.0 lot, EURUSD):     ${pip_val:.2f}")
    print(f"Position size (1% risk, 30 pip stop): {size:.2f} lots")
    print(f"Kelly fraction (55% win rate, 1.2 R):  {kelly:.2%}")

    print("\nDone. See README.md and tiqh/strategies/ for more.")


if __name__ == "__main__":
    main()
