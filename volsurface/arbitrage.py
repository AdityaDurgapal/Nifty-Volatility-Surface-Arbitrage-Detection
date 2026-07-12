"""Static no-arbitrage diagnostics on fitted SVI slices and raw quotes.

Butterfly: Gatheral's g-function must be non-negative for the implied density
to be non-negative:
    g(k) = (1 - k w'/(2w))^2 - (w'^2 / 4)(1/w + 1/4) + w''/2
Calendar: total implied variance must be non-decreasing in maturity at fixed
log-moneyness.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .svi import SVIFit, svi_total_variance


def svi_g_function(fit: SVIFit, k: np.ndarray) -> np.ndarray:
    k = np.asarray(k, float)
    a, b, rho, m, sigma = fit.params
    d = k - m
    root = np.sqrt(d * d + sigma * sigma)
    w = np.maximum(svi_total_variance(k, *fit.params), 1e-12)
    wp = b * (rho + d / root)
    wpp = b * sigma * sigma / root**3
    return (1 - k * wp / (2 * w)) ** 2 - (wp * wp / 4) * (1 / w + 0.25) + wpp / 2


def butterfly_check(fit: SVIFit, n_grid: int = 201) -> dict:
    """Scan g(k) over the quoted strike range of one fitted slice."""
    k = np.linspace(fit.k_min, fit.k_max, n_grid)
    g = svi_g_function(fit, k)
    bad = g < 0
    return {
        "violated": bool(bad.any()),
        "worst_g": float(g.min()),
        "frac_violated": float(bad.mean()),
    }


def calendar_check(fits: list[SVIFit], n_grid: int = 101) -> list[dict]:
    """Compare every adjacent-maturity pair of one day's slices on the
    overlapping log-moneyness range; report crossings of total variance."""
    fits = sorted(fits, key=lambda f: f.T)
    out = []
    for near, far in zip(fits, fits[1:]):
        lo, hi = max(near.k_min, far.k_min), min(near.k_max, far.k_max)
        if lo >= hi:
            continue
        k = np.linspace(lo, hi, n_grid)
        w_near = svi_total_variance(k, *near.params)
        w_far = svi_total_variance(k, *far.params)
        crossing = w_near > w_far + 1e-8
        out.append({
            "T_near": near.T, "T_far": far.T,
            "violated": bool(crossing.any()),
            "frac_violated": float(crossing.mean()),
            "max_crossing": float(np.max(w_near - w_far)),
        })
    return out


TICK = 0.05            # NSE option premium tick size (INR)
CONVEXITY_TOL = 1.0    # INR per butterfly: flag only credits that clear ~20 ticks
                       # of round-trip transaction cost (4 legs x ~5 ticks spread)
RAW_MIN_OI = 100
RAW_MIN_VOLUME = 100   # every leg must be a genuinely traded quote
RAW_MONEYNESS = 0.15


def raw_convexity_check(chain: pd.DataFrame) -> dict:
    """Model-free butterfly test on one expiry's raw call settle prices.

    Convexity of C(K): the mid strike of every triple must not exceed the
    linear interpolation of its neighbours by more than the tolerance
    (otherwise the long butterfly K1/K2/K3 locks in a riskless profit).

    Only quotes that actually traded on the day (volume > 0), carry open
    interest and sit near or out of the money are tested: in-the-money call
    settle prices are frequently stale or exchange-theoretical and flag
    spurious "arbitrage". The butterfly credit must exceed CONVEXITY_TOL
    (or 20bp of premium if larger), so a flag represents a mispricing that
    would survive realistic transaction costs, not quote noise.
    """
    spot = chain["UndrlygPric"].iloc[0]
    calls = (
        chain[
            (chain.OptnTp == "CE")
            & (chain.SttlmPric > 0)
            & (chain.OpnIntrst >= RAW_MIN_OI)
            & (chain.TtlTradgVol >= RAW_MIN_VOLUME)
            & (chain.StrkPric / spot >= 0.97)
            & (chain.StrkPric / spot - 1 <= RAW_MONEYNESS)
        ]
        .sort_values("StrkPric")
        .drop_duplicates("StrkPric")
    )
    K = calls.StrkPric.to_numpy(float)
    C = calls.SttlmPric.to_numpy(float)
    if len(K) < 3:
        return {"n_triples": 0, "n_violations": 0}
    lam = (K[2:] - K[1:-1]) / (K[2:] - K[:-2])
    interp = lam * C[:-2] + (1 - lam) * C[2:]
    tol = np.maximum(CONVEXITY_TOL, 0.002 * C[1:-1])
    viol = C[1:-1] > interp + tol
    return {"n_triples": int(len(viol)), "n_violations": int(viol.sum())}
