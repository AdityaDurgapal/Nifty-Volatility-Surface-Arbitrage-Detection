"""Daily surface summary metrics and the event study around RBI / Budget days."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from .svi import SVIFit, svi_total_variance, svi_vol

FRONT_MIN_DAYS = 5 / 365.0   # skip the expiring weekly: last-day noise dominates
CM_DAYS = 30                  # constant-maturity tenor for the headline series


def _interp_cm_variance(fits: list[SVIFit], k: float, tenor_years: float) -> float | None:
    """Linear interpolation of total variance in maturity at fixed log-moneyness."""
    fits = sorted(fits, key=lambda f: f.T)
    ws = [float(svi_total_variance(np.array([k]), *f.params)[0]) for f in fits]
    Ts = [f.T for f in fits]
    if len(Ts) < 2 or not (Ts[0] <= tenor_years <= Ts[-1]):
        return None
    w = float(np.interp(tenor_years, Ts, ws))
    return w


def daily_metrics(day_fits: dict[dt.date, list[SVIFit]]) -> pd.DataFrame:
    """One row per trading day: front-month & 30d ATM IV, 95/105 skew."""
    rows = []
    for trade, fits in sorted(day_fits.items()):
        usable = [f for f in fits if f.T >= FRONT_MIN_DAYS and f.k_min < 0 < f.k_max]
        if not usable:
            continue
        front = min(usable, key=lambda f: f.T)
        atm_front = float(svi_vol(front, np.array([0.0]))[0])
        k_lo, k_hi = np.log(0.95), np.log(1.05)
        skew = float(svi_vol(front, np.array([k_lo]))[0] - svi_vol(front, np.array([k_hi]))[0])
        w30 = _interp_cm_variance(usable, 0.0, CM_DAYS / 365.0)
        atm_30 = float(np.sqrt(w30 / (CM_DAYS / 365.0))) if w30 else np.nan
        rows.append(dict(
            trade_date=trade, atm_iv_front=atm_front, atm_iv_30d=atm_30,
            skew_95_105=skew, front_T_days=front.T * 365.0, n_slices=len(usable),
        ))
    return pd.DataFrame(rows).set_index("trade_date").sort_index()


def event_study(metrics: pd.DataFrame, events: list[dict], window: int = 5) -> pd.DataFrame:
    """Align each event on its decision day (or next trading day) and measure
    the pre-event IV run-up and the post-event IV change ("crush")."""
    dates = metrics.index.to_list()
    rows = []
    for ev in events:
        ev_date = ev["date"] if isinstance(ev["date"], dt.date) else dt.date.fromisoformat(str(ev["date"]))
        on_or_after = [d for d in dates if d >= ev_date]
        if not on_or_after:
            continue
        t0 = on_or_after[0]
        i0 = dates.index(t0)
        if (t0 - ev_date).days > 4 or i0 < window or i0 + window >= len(dates):
            continue  # event not inside a downloaded window
        win = metrics.iloc[i0 - window: i0 + window + 1]
        col = "atm_iv_30d" if win["atm_iv_30d"].notna().all() else "atm_iv_front"
        iv = win[col].to_numpy()
        rows.append(dict(
            label=ev["label"], type=ev["type"], event_date=ev_date, t0=t0,
            iv_measure=col,
            iv_pre5=iv[0], iv_pre1=iv[window - 1], iv_t0=iv[window],
            iv_post1=iv[window + 1], iv_post5=iv[-1],
            runup=iv[window - 1] - iv[0],
            crush=iv[window + 1] - iv[window - 1],
            skew_change=win["skew_95_105"].iloc[-1] - win["skew_95_105"].iloc[0],
            path=iv.tolist(),
        ))
    return pd.DataFrame(rows)


def event_summary(study: pd.DataFrame) -> pd.DataFrame:
    """Average run-up / crush in vol points, grouped by event type."""
    if study.empty:
        return pd.DataFrame()
    agg = study.groupby("type").agg(
        n_events=("label", "count"),
        avg_runup_volpts=("runup", lambda s: 100 * s.mean()),
        avg_crush_volpts=("crush", lambda s: 100 * s.mean()),
        max_crush_volpts=("crush", lambda s: 100 * s.min()),
    )
    return agg.round(2)
