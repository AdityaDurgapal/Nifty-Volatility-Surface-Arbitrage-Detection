import numpy as np

from volsurface import arbitrage
from volsurface.svi import SVIFit, fit_svi, svi_total_variance, svi_vol


def synthetic_smile(n=25, a=0.0015, b=0.02, rho=-0.55, m=0.01, sigma=0.12, T=30 / 365):
    k = np.linspace(-0.12, 0.12, n)
    w = svi_total_variance(k, a, b, rho, m, sigma)
    return k, np.sqrt(w / T), T


def test_svi_recovers_synthetic_smile():
    k, iv, T = synthetic_smile()
    fit = fit_svi(k, iv, T)
    assert fit is not None
    assert fit.rmse_vol < 1e-3  # < 0.1 vol pt on noiseless input
    assert -1 < fit.rho < 0     # equity-style negative skew recovered


def test_svi_robust_to_noise():
    rng = np.random.default_rng(7)
    k, iv, T = synthetic_smile()
    fit = fit_svi(k, iv + rng.normal(0, 0.002, len(k)), T)
    assert fit is not None
    assert fit.rmse_vol < 0.005  # within ~0.5 vol pts


def test_gfunction_nonnegative_on_sane_params():
    fit = SVIFit(a=0.0015, b=0.02, rho=-0.55, m=0.01, sigma=0.12, T=30 / 365,
                 rmse_vol=0.0, n_quotes=25, k_min=-0.12, k_max=0.12)
    chk = arbitrage.butterfly_check(fit)
    assert not chk["violated"]


def test_calendar_check_flags_crossing():
    near = SVIFit(a=0.004, b=0.01, rho=-0.3, m=0.0, sigma=0.1, T=7 / 365,
                  rmse_vol=0, n_quotes=10, k_min=-0.1, k_max=0.1)
    far = SVIFit(a=0.001, b=0.01, rho=-0.3, m=0.0, sigma=0.1, T=30 / 365,
                 rmse_vol=0, n_quotes=10, k_min=-0.1, k_max=0.1)
    out = arbitrage.calendar_check([near, far])
    assert out and out[0]["violated"]  # near total variance sits above far => arb


def test_svi_vol_positive():
    fit = SVIFit(a=0.0015, b=0.02, rho=-0.55, m=0.01, sigma=0.12, T=30 / 365,
                 rmse_vol=0.0, n_quotes=25, k_min=-0.12, k_max=0.12)
    assert (svi_vol(fit, np.linspace(-0.2, 0.2, 50)) > 0).all()
