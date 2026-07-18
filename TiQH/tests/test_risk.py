import pytest

from tiqh import risk


def test_pip_size_standard_vs_jpy():
    assert risk.pip_size("EURUSD") == 0.0001
    assert risk.pip_size("USDJPY") == 0.01
    assert risk.pip_size("eur/usd") == 0.0001


def test_pip_size_rejects_bad_pair():
    with pytest.raises(ValueError):
        risk.pip_size("EUR")


def test_pip_value_standard_lot_eurusd():
    # EURUSD, 1 standard lot, USD account: pip = 0.0001 * 100,000 = $10
    value = risk.pip_value("EURUSD", lot_size=1.0)
    assert value == pytest.approx(10.0)


def test_pip_value_mini_lot():
    value = risk.pip_value("EURUSD", lot_size=0.1)
    assert value == pytest.approx(1.0)


def test_position_size_fixed_fractional_known_case():
    # $10,000 account, risk 1% = $100, stop 50 pips, pip value $10/lot
    # -> risk_per_lot = 50 * 10 = $500 -> size = 100/500 = 0.2 lots
    size = risk.position_size_fixed_fractional(
        account_balance=10_000, risk_pct=0.01, stop_loss_pips=50, pip_value_per_lot=10.0
    )
    assert size == pytest.approx(0.2)


def test_position_size_zero_for_invalid_stop():
    size = risk.position_size_fixed_fractional(10_000, 0.01, 0, 10.0)
    assert size == 0.0


def test_kelly_fraction_known_case():
    # 60% win rate, 1:1 win/loss ratio -> f* = 0.6 - 0.4/1 = 0.2
    f = risk.kelly_fraction(win_rate=0.6, win_loss_ratio=1.0)
    assert f == pytest.approx(0.2)


def test_kelly_fraction_clips_negative_to_zero():
    # 20% win rate, 1:1 ratio -> f* = 0.2 - 0.8 = -0.6 -> clipped to 0
    f = risk.kelly_fraction(win_rate=0.2, win_loss_ratio=1.0)
    assert f == 0.0


def test_max_position_size_known_case():
    # $1,000 balance, 50x leverage, price 1.10 -> buying power 50,000 / 1.10
    size = risk.max_position_size(account_balance=1_000, leverage=50, price=1.10)
    assert size == pytest.approx(50_000 / 1.10)


def test_max_position_size_rejects_non_positive():
    with pytest.raises(ValueError):
        risk.max_position_size(0, 50, 1.10)
