import numpy as np
import pytest

from volsurface import pricing


@pytest.mark.parametrize("cp", ["CE", "PE"])
@pytest.mark.parametrize("K", [22000, 24000, 25000, 26000, 28000])
@pytest.mark.parametrize("sigma", [0.08, 0.15, 0.40])
def test_iv_roundtrip(cp, K, sigma):
    F, T = 24500.0, 30 / 365
    price = pricing.black76_price(F, K, T, sigma, cp)
    iv = pricing.implied_vol(price, F, K, T, cp)
    assert iv is not None
    assert abs(iv - sigma) < 1e-6


def test_put_call_parity():
    F, K, T, sigma = 24500.0, 24000.0, 45 / 365, 0.14
    c = pricing.black76_price(F, K, T, sigma, "CE")
    p = pricing.black76_price(F, K, T, sigma, "PE")
    disc = np.exp(-pricing.RISK_FREE_RATE * T)
    assert abs((c - p) - disc * (F - K)) < 1e-8


def test_below_intrinsic_rejected():
    F, K, T = 24500.0, 23000.0, 30 / 365
    assert pricing.implied_vol(100.0, F, K, T, "CE") is None  # < intrinsic ~1493


def test_vega_positive_atm():
    assert pricing.black76_vega(24500, 24500, 30 / 365, 0.13) > 0
