"""Raw-SVI smile calibration (Gatheral 2004).

Total implied variance per expiry:  w(k) = a + b * (rho*(k - m) + sqrt((k - m)^2 + sigma^2))

Calibration follows the Zeliade quasi-explicit scheme: for fixed (m, sigma) the
model is linear in (a, b*rho, b), solved as a bounded linear least-squares
problem; an outer Nelder-Mead searches (m, sigma); a final L-BFGS-B polish runs
on all five parameters.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import lsq_linear, minimize

RHO_CAP = 0.999


@dataclass
class SVIFit:
    a: float
    b: float
    rho: float
    m: float
    sigma: float
    T: float
    rmse_vol: float      # RMSE of fitted vs market implied vol (in vol units)
    n_quotes: int
    k_min: float
    k_max: float

    @property
    def params(self) -> tuple[float, float, float, float, float]:
        return (self.a, self.b, self.rho, self.m, self.sigma)


def svi_total_variance(k: np.ndarray, a: float, b: float, rho: float, m: float, sigma: float) -> np.ndarray:
    d = np.asarray(k) - m
    return a + b * (rho * d + np.sqrt(d * d + sigma * sigma))


def _inner_linear_fit(k: np.ndarray, w: np.ndarray, wts: np.ndarray, m: float, sigma: float):
    """Best (a, b*rho, b) for fixed (m, sigma) via bounded weighted linear LSQ."""
    d = k - m
    X = np.column_stack([np.ones_like(d), d, np.sqrt(d * d + sigma * sigma)])
    sw = np.sqrt(wts)
    w_max = w.max()
    res = lsq_linear(
        X * sw[:, None], w * sw,
        bounds=([0.0, -np.inf, 1e-8], [w_max, np.inf, np.inf]),
        method="bvls",
    )
    a, c, b = res.x
    b = max(b, 1e-8)
    rho = np.clip(c / b, -RHO_CAP, RHO_CAP)
    return a, b, rho


def _vol_rmse(k, w, T, params) -> float:
    w_fit = np.maximum(svi_total_variance(k, *params), 1e-10)
    return float(np.sqrt(np.mean((np.sqrt(w_fit / T) - np.sqrt(w / T)) ** 2)))


def fit_svi(k: np.ndarray, iv: np.ndarray, T: float, weights: np.ndarray | None = None) -> SVIFit | None:
    """Calibrate raw SVI to one smile. Needs >= 6 quotes to be meaningful."""
    k = np.asarray(k, float)
    iv = np.asarray(iv, float)
    if len(k) < 6:
        return None
    w = iv * iv * T
    wts = np.ones_like(k) if weights is None else np.asarray(weights, float)
    wts = wts / wts.sum()

    def outer(theta):
        m, lg_sigma = theta
        a, b, rho = _inner_linear_fit(k, w, wts, m, np.exp(lg_sigma))
        resid = svi_total_variance(k, a, b, rho, m, np.exp(lg_sigma)) - w
        return float(np.sum(wts * resid * resid))

    best, best_val = None, np.inf
    for m0 in (np.median(k), 0.0, k[np.argmin(iv)]):
        res = minimize(outer, x0=[m0, np.log(0.1)], method="Nelder-Mead",
                       options={"xatol": 1e-5, "fatol": 1e-12, "maxiter": 400})
        if res.fun < best_val:
            best, best_val = res, res.fun
    m, sigma = best.x[0], float(np.exp(best.x[1]))
    a, b, rho = _inner_linear_fit(k, w, wts, m, sigma)

    # Full 5-parameter polish
    def full(theta):
        resid = svi_total_variance(k, *theta) - w
        return float(np.sum(wts * resid * resid))

    span = max(k.max() - k.min(), 0.05)
    res = minimize(
        full, x0=[a, b, rho, m, sigma], method="L-BFGS-B",
        bounds=[(0.0, w.max()), (1e-8, 10.0), (-RHO_CAP, RHO_CAP),
                (k.min() - span, k.max() + span), (1e-4, 2.0)],
    )
    a, b, rho, m, sigma = res.x
    params = (a, b, rho, m, sigma)
    return SVIFit(a, b, rho, m, sigma, T, _vol_rmse(k, w, T, params), len(k),
                  float(k.min()), float(k.max()))


def svi_vol(fit: SVIFit, k: np.ndarray) -> np.ndarray:
    w = np.maximum(svi_total_variance(np.asarray(k, float), *fit.params), 1e-10)
    return np.sqrt(w / fit.T)
