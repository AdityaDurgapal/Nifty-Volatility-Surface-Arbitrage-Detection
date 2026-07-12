"""Black-76 pricing, implied volatility inversion and forward extraction.

Working on the forward (Black-76) sidesteps dividend-yield estimation for the
Nifty index: the forward is implied directly from market prices, first via
put-call parity on liquid strike pairs, falling back to the futures curve.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

DAYS_PER_YEAR = 365.0
RISK_FREE_RATE = 0.06  # approximate INR short rate; parity forward absorbs the error
MIN_VOL, MAX_VOL = 1e-4, 5.0


def black76_price(F: float, K: float, T: float, sigma: float, cp: str, r: float = RISK_FREE_RATE) -> float:
    """Undiscounted-forward Black-76 price of a European option."""
    disc = math.exp(-r * T)
    if sigma <= 0 or T <= 0:
        intrinsic = max(F - K, 0.0) if cp == "CE" else max(K - F, 0.0)
        return disc * intrinsic
    st = sigma * math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * st * st) / st
    d2 = d1 - st
    if cp == "CE":
        return disc * (F * norm.cdf(d1) - K * norm.cdf(d2))
    return disc * (K * norm.cdf(-d2) - F * norm.cdf(-d1))


def black76_vega(F: float, K: float, T: float, sigma: float, r: float = RISK_FREE_RATE) -> float:
    if sigma <= 0 or T <= 0:
        return 0.0
    st = sigma * math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * st * st) / st
    return math.exp(-r * T) * F * norm.pdf(d1) * math.sqrt(T)


def implied_vol(price: float, F: float, K: float, T: float, cp: str, r: float = RISK_FREE_RATE) -> float | None:
    """Invert Black-76 via Brent. Returns None when the quote violates static bounds."""
    if T <= 0 or price <= 0:
        return None
    disc = math.exp(-r * T)
    intrinsic = disc * (max(F - K, 0.0) if cp == "CE" else max(K - F, 0.0))
    upper = disc * (F if cp == "CE" else K)
    if price <= intrinsic + 1e-10 or price >= upper - 1e-10:
        return None

    def objective(sig: float) -> float:
        return black76_price(F, K, T, sig, cp, r) - price

    try:
        lo, hi = objective(MIN_VOL), objective(MAX_VOL)
        if lo * hi > 0:
            return None
        return brentq(objective, MIN_VOL, MAX_VOL, xtol=1e-8, maxiter=200)
    except (ValueError, RuntimeError):
        return None


def parity_forward(chain: pd.DataFrame, r: float = RISK_FREE_RATE) -> float | None:
    """Implied forward from put-call parity: F = K + e^{rT} (C - P).

    Uses the five strike pairs nearest the underlying with open interest on both
    legs; the median tames stale quotes.
    """
    T = chain["T"].iloc[0]
    ce = chain[(chain.OptnTp == "CE") & (chain.OpnIntrst > 0) & (chain.SttlmPric > 0)]
    pe = chain[(chain.OptnTp == "PE") & (chain.OpnIntrst > 0) & (chain.SttlmPric > 0)]
    pairs = ce.merge(pe, on="StrkPric", suffixes=("_c", "_p"))
    if pairs.empty:
        return None
    spot = chain["UndrlygPric"].iloc[0]
    pairs = pairs.assign(dist=(pairs.StrkPric - spot).abs()).nsmallest(5, "dist")
    fwd = pairs.StrkPric + math.exp(r * T) * (pairs.SttlmPric_c - pairs.SttlmPric_p)
    return float(fwd.median())


def carry_forward(spot: float, T: float, futures: pd.DataFrame) -> float | None:
    """Forward from the nearest listed futures contract's implied carry."""
    futs = futures[(futures["T"] > 1.0 / DAYS_PER_YEAR) & (futures.SttlmPric > 0)]
    if futs.empty:
        return None
    near = futs.loc[(futs["T"]).idxmin()]
    carry = math.log(near.SttlmPric / spot) / near["T"]
    return float(spot * math.exp(carry * T))
