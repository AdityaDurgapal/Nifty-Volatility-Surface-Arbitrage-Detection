# Nifty Volatility Surface: SVI Construction, Arbitrage Detection & Event Studies

**Builds the Nifty 50 implied-volatility surface from real NSE end-of-day option data, calibrates SVI smiles, scans for static-arbitrage violations, and measures how the surface deforms around RBI policy decisions and Union Budget days.**

<p align="center">
  <img src="results/figures/smile_fits.png" width="70%">
</p>

## Headline numbers (auto-generated: [`results/metrics.md`](results/metrics.md))

- **~204,000** raw NIFTY option quotes parsed from **123 trading days** of NSE F&O bhavcopies (11 event windows, Jan 2025 – Jun 2026)
- **~63,000** filtered OTM quotes inverted to implied vol (Black-76, Brent root-finding, parity-implied forwards)
- **944 SVI smile slices** calibrated with **median RMSE ≈ 0.8 vol points** (quasi-explicit inner fit + L-BFGS-B polish)
- Static-arbitrage scan: butterfly (Gatheral *g*-function) violations on **~3% of fitted slices**; calendar (total-variance crossing) on **~14% of adjacent-expiry pairs**; model-free convexity breaks worth >₹1 per butterfly on **~7% of liquid strike triples** — a measured artifact of non-synchronous EOD settle prints
- Event study across **11 events** (9 RBI MPC decisions + 2 Union Budgets): systematic post-event IV decline, with single-event crushes up to **~5 vol points** (exact averages in `results/metrics.md`)

## Method

**Data** ([`volsurface/data.py`](volsurface/data.py)). Daily NSE F&O bhavcopies (UDiFF CSVs) are downloaded straight from the NSE archive for ±9 calendar days around each event in [`config/events.yaml`](config/events.yaml) — including the special Saturday/Sunday Budget trading sessions — and cached under `data/raw/` (gitignored).

**Implied vols** ([`volsurface/pricing.py`](volsurface/pricing.py), [`volsurface/surface.py`](volsurface/surface.py)). Working under Black-76 on the forward sidesteps dividend estimation: the forward per expiry is implied from put-call parity on the five most-ATM strike pairs (futures-carry fallback). Quotes are filtered (OTM only, OI ≥ 100, premium ≥ ₹0.50, |log-moneyness| ≤ 0.20, 2–200 days to expiry) and inverted with Brent's method.

**SVI calibration** ([`volsurface/svi.py`](volsurface/svi.py)). Raw SVI total variance `w(k) = a + b(ρ(k−m) + √((k−m)² + σ²))`, fitted per (day, expiry) with the Zeliade quasi-explicit scheme — for fixed `(m, σ)` the problem is linear in `(a, bρ, b)` and solved as bounded linear least squares; Nelder-Mead searches the outer pair and a 5-parameter L-BFGS-B polish finishes, vega-weighted.

**No-arbitrage diagnostics** ([`volsurface/arbitrage.py`](volsurface/arbitrage.py)).
- *Butterfly:* Gatheral's `g(k) ≥ 0` scanned across each fitted slice's quoted range (negative `g` ⇔ negative implied density).
- *Calendar:* total implied variance must be non-decreasing in maturity at fixed log-moneyness; adjacent expiries compared on their overlapping strike range.
- *Model-free convexity:* call settle prices must be convex in strike; only triples where all three legs traded ≥100 lots are tested and the butterfly credit must exceed max(₹1, 20bp) so flags survive realistic transaction costs.

**Event study** ([`volsurface/events.py`](volsurface/events.py)). Daily 30-day constant-maturity ATM IV (total-variance interpolation across expiries), front-month ATM IV and 95/105 skew; each event aligned on its decision day with a ±5 trading-day window to measure pre-event run-up and post-event reset ("IV crush").

## Results

| | |
|---|---|
| ![surface](results/figures/surface_heatmap.png) | ![events](results/figures/event_paths.png) |
| ![timeseries](results/figures/atm_iv_timeseries.png) | ![crush](results/figures/event_crush.png) |

## Reproduce

```bash
pip install -r requirements.txt
python3 scripts/download_data.py    # ~123 bhavcopies from the NSE archive (~2 min)
python3 scripts/run_pipeline.py     # IVs -> SVI -> arb scan -> event study -> figures + metrics
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest   # 38 unit tests (pricing round-trips, SVI recovery, arb checks)
```

## Layout

```
config/events.yaml        RBI MPC decision days + Budget days, Jan 2025 – Jun 2026
volsurface/               data | pricing | surface | svi | arbitrage | events | plots
scripts/download_data.py  NSE bhavcopy downloader (event windows only)
scripts/run_pipeline.py   end-to-end pipeline
data/processed/           smiles.csv.gz, svi_fits.csv, daily_metrics.csv (committed)
results/                  metrics.{json,md} + figures/ (committed)
tests/                    38 tests
```

## Caveats

- EOD settle prices are not synchronous tradable quotes: flagged "arbitrages" quantify data-quality artifacts and quote staleness, not free money. That is itself the point of the diagnostic — the same checks are used to clean surfaces before model fitting on a desk.
- Discounting uses a flat 6% INR rate; parity-implied forwards absorb most of the resulting error.
- Weekly Nifty expiries mean the front slice rolls fast; event metrics therefore lead with the 30-day constant-maturity series rather than raw front-month IV.
