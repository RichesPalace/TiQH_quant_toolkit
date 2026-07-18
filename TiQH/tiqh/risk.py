"""
Position sizing and money-management utilities for forex trading.

Pip/lot conventions follow standard retail forex definitions:

- A "standard lot" is 100,000 units of the base currency.
- For a pair quoted as XXX/YYY where YYY is the account currency, one pip
  (0.0001 for most pairs, 0.01 for JPY pairs) on one standard lot is worth
  ``pip_size * lot_size`` in the *quote* currency. Converting to account
  currency requires the quote->account exchange rate, which is 1.0 when the
  quote currency already is the account currency.
"""

from __future__ import annotations

__all__ = [
    "pip_size",
    "pip_value",
    "position_size_fixed_fractional",
    "kelly_fraction",
    "max_position_size",
]


def pip_size(pair: str) -> float:
    """
    Standard pip size for a currency pair, e.g. ``"EURUSD"`` -> 0.0001,
    ``"USDJPY"`` -> 0.01.

    `pair` should be a 6-letter code (no separator), case-insensitive.
    """
    pair = pair.upper().replace("/", "").replace("_", "")
    if len(pair) != 6:
        raise ValueError(f"pair must be a 6-letter code like 'EURUSD', got {pair!r}")
    return 0.01 if pair.endswith("JPY") else 0.0001


def pip_value(
    pair: str,
    lot_size: float,
    quote_to_account_rate: float = 1.0,
    units_per_lot: float = 100_000,
) -> float:
    """
    Monetary value of one pip move, in account currency.

    Parameters
    ----------
    pair:
        Currency pair code, e.g. "EURUSD".
    lot_size:
        Position size in lots (1.0 = standard lot = 100,000 units by default).
    quote_to_account_rate:
        Exchange rate to convert 1 unit of quote currency into account
        currency. Use 1.0 when the quote currency equals the account
        currency (e.g. EURUSD with a USD account).
    units_per_lot:
        Units in one lot (100,000 for standard, 10,000 for mini, 1,000 for
        micro).
    """
    if lot_size <= 0:
        raise ValueError("lot_size must be positive")
    size = pip_size(pair)
    units = lot_size * units_per_lot
    return size * units * quote_to_account_rate


def position_size_fixed_fractional(
    account_balance: float,
    risk_pct: float,
    stop_loss_pips: float,
    pip_value_per_lot: float,
) -> float:
    """
    Lot size such that a full stop-loss hit risks exactly `risk_pct` of
    account balance.

    Parameters
    ----------
    account_balance:
        Current account equity/balance in account currency.
    risk_pct:
        Fraction of account to risk per trade, e.g. 0.01 for 1%.
    stop_loss_pips:
        Distance to stop loss, in pips.
    pip_value_per_lot:
        Monetary value of one pip for a single lot (see `pip_value` with
        `lot_size=1.0`).

    Returns
    -------
    Recommended position size in lots. Returns 0.0 if any input makes the
    trade un-sizeable (non-positive stop distance, etc.).
    """
    if account_balance <= 0:
        raise ValueError("account_balance must be positive")
    if not 0 < risk_pct < 1:
        raise ValueError("risk_pct must be in (0, 1)")
    if stop_loss_pips <= 0 or pip_value_per_lot <= 0:
        return 0.0

    dollars_at_risk = account_balance * risk_pct
    risk_per_lot = stop_loss_pips * pip_value_per_lot
    return dollars_at_risk / risk_per_lot


def kelly_fraction(win_rate: float, win_loss_ratio: float) -> float:
    """
    Kelly criterion optimal bet fraction for a binary win/lose bet.

        f* = win_rate - (1 - win_rate) / win_loss_ratio

    `win_loss_ratio` is the ratio of average win size to average loss size
    (both expressed as positive numbers). Result is clipped to [0, 1] since
    negative or >1 "full Kelly" fractions are not meaningful position sizes
    in this context; most practitioners further scale this down
    ("fractional Kelly") before use.
    """
    if not 0 <= win_rate <= 1:
        raise ValueError("win_rate must be in [0, 1]")
    if win_loss_ratio <= 0:
        raise ValueError("win_loss_ratio must be positive")

    f = win_rate - (1.0 - win_rate) / win_loss_ratio
    return max(0.0, min(1.0, f))


def max_position_size(account_balance: float, leverage: float, price: float) -> float:
    """
    Maximum notional units of the base currency purchasable given account
    balance, leverage, and current price (quote per base unit).
    """
    if account_balance <= 0 or leverage <= 0 or price <= 0:
        raise ValueError("account_balance, leverage, and price must all be positive")
    buying_power = account_balance * leverage
    return buying_power / price
