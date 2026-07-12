"""Turn a day's NIFTY option chain into cleaned implied-vol smiles per expiry."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from . import pricing
from .pricing import DAYS_PER_YEAR

# Quote filters
MIN_T_DAYS = 2            # drop expiring/expired lines (settlement noise)
MAX_T_DAYS = 200          # beyond ~6m Nifty quotes are sparse
MIN_SETTLE = 0.5          # below a few ticks the IV inversion is meaningless
MIN_OI = 100              # require some open interest
MONEYNESS_BAND = 0.20     # |log(K/F)| cap


def year_fraction(trade: dt.date, expiry: dt.date) -> float:
    return (expiry - trade).days / DAYS_PER_YEAR


def build_smiles(opts: pd.DataFrame, futs: pd.DataFrame) -> pd.DataFrame:
    """Compute filtered OTM implied vols for one trading day.

    Returns rows (trade_date, expiry, T, F, strike, k, iv, vega, oi, volume),
    where k = log(K/F) is log-moneyness.
    """
    trade = opts["TradDt"].iloc[0]
    futs = futs.assign(T=[year_fraction(trade, x) for x in futs["XpryDt"]])
    out = []
    for expiry, chain in opts.groupby("XpryDt"):
        T = year_fraction(trade, expiry)
        if not (MIN_T_DAYS / DAYS_PER_YEAR <= T <= MAX_T_DAYS / DAYS_PER_YEAR):
            continue
        chain = chain.assign(T=T)
        F = pricing.parity_forward(chain)
        if F is None or not np.isfinite(F) or F <= 0:
            F = pricing.carry_forward(chain["UndrlygPric"].iloc[0], T, futs)
        if F is None:
            continue
        liquid = chain[
            (chain.SttlmPric >= MIN_SETTLE)
            & (chain.OpnIntrst >= MIN_OI)
            & (np.abs(np.log(chain.StrkPric / F)) <= MONEYNESS_BAND)
        ]
        # Out-of-the-money quotes only: OTM options carry the vol information
        otm = liquid[
            ((liquid.OptnTp == "CE") & (liquid.StrkPric >= F))
            | ((liquid.OptnTp == "PE") & (liquid.StrkPric < F))
        ]
        for row in otm.itertuples():
            iv = pricing.implied_vol(row.SttlmPric, F, row.StrkPric, T, row.OptnTp)
            if iv is None or not (0.03 <= iv <= 1.5):
                continue
            out.append(
                dict(
                    trade_date=trade, expiry=expiry, T=T, F=F,
                    strike=row.StrkPric, k=float(np.log(row.StrkPric / F)),
                    iv=iv, vega=pricing.black76_vega(F, row.StrkPric, T, iv),
                    oi=row.OpnIntrst, volume=row.TtlTradgVol,
                )
            )
    return pd.DataFrame(out)


def build_all_smiles(opts: pd.DataFrame, futs: pd.DataFrame) -> pd.DataFrame:
    """Run build_smiles for every trade date present in the data."""
    frames = []
    for trade, day_opts in opts.groupby("TradDt"):
        day_futs = futs[futs["TradDt"] == trade]
        smiles = build_smiles(day_opts.reset_index(drop=True), day_futs)
        if not smiles.empty:
            frames.append(smiles)
    return pd.concat(frames, ignore_index=True)
