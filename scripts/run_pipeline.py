"""End-to-end pipeline: parse cached bhavcopies -> implied vols -> SVI fits ->
arbitrage scan -> event study -> figures + results/metrics.{json,md}."""

from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from volsurface import arbitrage, data, events, plots, surface  # noqa: E402
from volsurface.svi import fit_svi  # noqa: E402

RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "events.yaml").read_text())

    print("1/6  parsing bhavcopies ...")
    opts, futs = data.load_all(RAW)
    n_days = opts.TradDt.nunique()
    print(f"     {len(opts):,} NIFTY option rows over {n_days} trading days")

    print("2/6  building implied-vol smiles ...")
    smiles = surface.build_all_smiles(opts, futs)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    smiles.to_csv(PROCESSED / "smiles.csv.gz", index=False)
    print(f"     {len(smiles):,} clean OTM implied vols")

    print("3/6  calibrating SVI per (day, expiry) ...")
    fits, fit_rows = {}, []
    for (trade, exp), grp in smiles.groupby(["trade_date", "expiry"]):
        fit = fit_svi(grp.k.to_numpy(), grp.iv.to_numpy(), grp["T"].iloc[0],
                      weights=grp.vega.to_numpy())
        if fit is None:
            continue
        fits[(trade, exp)] = fit
        fit_rows.append(dict(trade_date=trade, expiry=exp, T=fit.T,
                             rmse_volpts=100 * fit.rmse_vol, n_quotes=fit.n_quotes,
                             a=fit.a, b=fit.b, rho=fit.rho, m=fit.m, sigma=fit.sigma))
    fitdf = pd.DataFrame(fit_rows)
    fitdf.to_csv(PROCESSED / "svi_fits.csv", index=False)
    print(f"     {len(fitdf):,} SVI slices | median RMSE "
          f"{fitdf.rmse_volpts.median():.2f} vol pts")

    print("4/6  no-arbitrage scan ...")
    bfly = {key: arbitrage.butterfly_check(fit) for key, fit in fits.items()}
    n_bfly = sum(v["violated"] for v in bfly.values())
    cal_rows = []
    day_fits: dict[dt.date, list] = {}
    for (trade, exp), fit in fits.items():
        day_fits.setdefault(trade, []).append(fit)
    for trade, flist in day_fits.items():
        for chk in arbitrage.calendar_check(flist):
            cal_rows.append(dict(trade_date=trade, **chk))
    caldf = pd.DataFrame(cal_rows)
    n_cal = int(caldf.violated.sum()) if not caldf.empty else 0
    conv_rows = []
    for (trade, exp), chain in opts.groupby(["TradDt", "XpryDt"]):
        chk = arbitrage.raw_convexity_check(chain)
        if chk["n_triples"]:
            conv_rows.append(dict(trade_date=trade, expiry=exp, **chk))
    convdf = pd.DataFrame(conv_rows)
    print(f"     butterfly: {n_bfly}/{len(bfly)} slices | calendar: "
          f"{n_cal}/{len(caldf)} adjacent pairs | raw convexity: "
          f"{int(convdf.n_violations.sum()):,} violations in {int(convdf.n_triples.sum()):,} triples")

    print("5/6  event study ...")
    metrics = events.daily_metrics(day_fits)
    metrics.to_csv(PROCESSED / "daily_metrics.csv")
    study = events.event_study(metrics, cfg["events"], window=cfg["window_days"])
    summary = events.event_summary(study)
    study.drop(columns="path").to_csv(RESULTS / "event_study.csv", index=False)
    print(summary.to_string())

    print("6/6  figures + metrics ...")
    sample_day = max(day_fits, key=lambda d: len(day_fits[d]))
    plots.plot_smile_fits(smiles, fits, sample_day, FIGURES)
    plots.plot_surface_heatmap(fits, sample_day, FIGURES)
    plots.plot_atm_timeseries(metrics, cfg["events"], FIGURES)
    if not study.empty:
        plots.plot_event_paths(study, cfg["window_days"], FIGURES)
        plots.plot_event_crush(study, FIGURES)

    headline = {
        "trading_days": int(n_days),
        "raw_option_rows": int(len(opts)),
        "clean_iv_quotes": int(len(smiles)),
        "svi_slices_fitted": int(len(fitdf)),
        "median_fit_rmse_volpts": round(float(fitdf.rmse_volpts.median()), 3),
        "p90_fit_rmse_volpts": round(float(fitdf.rmse_volpts.quantile(0.9)), 3),
        "butterfly_violations": {"n": n_bfly, "of": len(bfly),
                                 "pct": round(100 * n_bfly / len(bfly), 2)},
        "calendar_violations": {"n": n_cal, "of": int(len(caldf)),
                                "pct": round(100 * n_cal / max(len(caldf), 1), 2)},
        "raw_convexity_violations": {"n": int(convdf.n_violations.sum()),
                                     "of_triples": int(convdf.n_triples.sum())},
        "events_analysed": int(len(study)),
        "event_summary": json.loads(summary.to_json(orient="index")),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "metrics.json").write_text(json.dumps(headline, indent=2, default=str))
    write_metrics_md(headline, study)
    print(f"     figures -> {FIGURES}  |  metrics -> {RESULTS/'metrics.json'}")


def write_metrics_md(h: dict, study: pd.DataFrame) -> None:
    ev_lines = ""
    for etype, row in h["event_summary"].items():
        ev_lines += (f"| {etype.upper()} | {row['n_events']} | "
                     f"{row['avg_runup_volpts']:+.2f} | {row['avg_crush_volpts']:+.2f} | "
                     f"{row['max_crush_volpts']:+.2f} |\n")
    md = f"""# Headline metrics (auto-generated by `scripts/run_pipeline.py`)

## Pipeline scale
- **{h['raw_option_rows']:,}** raw NIFTY option quotes parsed across **{h['trading_days']}** trading days (11 event windows, Jan 2025 – Jun 2026)
- **{h['clean_iv_quotes']:,}** filtered OTM quotes inverted to implied vol (Black-76, Brent root-finding)
- **{h['svi_slices_fitted']:,}** SVI smile slices calibrated (quasi-explicit + L-BFGS-B polish)

## Fit quality
- Median calibration RMSE: **{h['median_fit_rmse_volpts']:.2f} vol pts** (90th pct: {h['p90_fit_rmse_volpts']:.2f})

## No-arbitrage scan
- Butterfly (Gatheral g < 0): **{h['butterfly_violations']['n']} / {h['butterfly_violations']['of']}** fitted slices ({h['butterfly_violations']['pct']}%)
- Calendar (total-variance crossing): **{h['calendar_violations']['n']} / {h['calendar_violations']['of']}** adjacent-expiry pairs ({h['calendar_violations']['pct']}%)
- Model-free convexity on raw call quotes: **{h['raw_convexity_violations']['n']:,}** violations in {h['raw_convexity_violations']['of_triples']:,} strike triples

## Event study ({h['events_analysed']} events)
| Type | n | Avg pre-event run-up (vol pts) | Avg post-event change (vol pts) | Largest crush |
|---|---|---|---|---|
{ev_lines}"""
    (RESULTS / "metrics.md").write_text(md)


if __name__ == "__main__":
    main()
