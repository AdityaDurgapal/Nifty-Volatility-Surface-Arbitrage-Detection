"""Publication-quality static figures for the repo README and results folder.

Style follows a validated data-viz palette: recessive hairline grid, thin marks,
2px lines, categorical hues assigned in fixed order, sequential single-hue ramp
for magnitude (the surface heatmap), text in ink tokens rather than series color.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from .svi import SVIFit, svi_vol

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"
SERIES = ["#2a78d6", "#1baf7a", "#eda100", "#008300", "#4a3aa7", "#e34948"]
BLUE_RAMP = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7",
             "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
CMAP_SEQ = LinearSegmentedColormap.from_list("seq_blue", BLUE_RAMP)

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": BASELINE, "axes.linewidth": 1.0,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1.0, "grid.linestyle": "-",
    "axes.spines.top": False, "axes.spines.right": False,
    "text.color": INK, "axes.labelcolor": INK_2, "xtick.color": MUTED, "ytick.color": MUTED,
    "font.family": "sans-serif", "font.size": 10.5,
    "axes.titlesize": 12, "axes.titleweight": "semibold", "axes.titlecolor": INK,
    "legend.frameon": False, "figure.dpi": 150,
})


def _finish(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_smile_fits(smiles: pd.DataFrame, fits: dict, trade: dt.date, out_dir: Path,
                    max_expiries: int = 4) -> Path:
    """Market implied vols (dots) vs fitted SVI (lines) for the nearest expiries."""
    day = smiles[smiles.trade_date == trade]
    expiries = sorted(day.expiry.unique())[:max_expiries]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for i, exp in enumerate(expiries):
        fit: SVIFit = fits.get((trade, exp))
        if fit is None:
            continue
        sub = day[day.expiry == exp]
        col = SERIES[i % len(SERIES)]
        ax.scatter(sub.k, 100 * sub.iv, s=22, color=col, alpha=0.75, linewidths=0, zorder=3)
        kk = np.linspace(fit.k_min, fit.k_max, 200)
        ax.plot(kk, 100 * svi_vol(fit, kk), color=col, lw=2, solid_capstyle="round",
                label=f"{exp:%d %b %Y}  ({(exp - trade).days}d)", zorder=4)
    ax.set_xlabel("log-moneyness  k = ln(K/F)")
    ax.set_ylabel("Implied vol (%)")
    ax.set_title(f"Nifty SVI smile calibration — {trade:%d %b %Y}")
    ax.legend(title=None, loc="upper right", fontsize=9)
    return _finish(fig, out_dir / "smile_fits.png")


def plot_surface_heatmap(fits: dict, trade: dt.date, out_dir: Path) -> Path:
    """Fitted IV surface for one day on a (log-moneyness x maturity) grid."""
    day_fits = sorted([f for (d, _), f in fits.items() if d == trade], key=lambda f: f.T)
    day_fits = [f for f in day_fits if f.T <= 130 / 365]
    kk = np.linspace(-0.12, 0.12, 121)
    iv_grid = np.vstack([100 * svi_vol(f, kk) for f in day_fits])
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    mesh = ax.pcolormesh(kk, [f.T * 365 for f in day_fits], iv_grid,
                         cmap=CMAP_SEQ, shading="nearest")
    ax.set_xlabel("log-moneyness  k = ln(K/F)")
    ax.set_ylabel("Days to expiry")
    ax.set_title(f"Nifty implied-vol surface (SVI-fitted) — {trade:%d %b %Y}")
    ax.grid(False)
    cbar = fig.colorbar(mesh, ax=ax, pad=0.02)
    cbar.set_label("Implied vol (%)", color=INK_2)
    cbar.ax.tick_params(color=MUTED, labelcolor=MUTED)
    cbar.outline.set_visible(False)
    return _finish(fig, out_dir / "surface_heatmap.png")


def plot_event_paths(study: pd.DataFrame, window: int, out_dir: Path) -> Path:
    """Average ATM IV path around the event day, RBI vs Budget."""
    t = np.arange(-window, window + 1)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for i, (etype, grp) in enumerate(study.groupby("type")):
        paths = 100 * np.vstack(grp.path.to_list())
        rel = paths - paths[:, window][:, None]  # centre on the event day
        mean = rel.mean(axis=0)
        col = SERIES[i % len(SERIES)]
        ax.plot(t, mean, color=col, lw=2, solid_capstyle="round",
                label=f"{etype.upper()} (n={len(grp)})", zorder=4)
        ax.scatter(t, mean, s=18, color=col, zorder=5, linewidths=1.5, edgecolors=SURFACE)
    ax.axvline(0, color=BASELINE, lw=1)
    ax.axhline(0, color=BASELINE, lw=1)
    ax.set_xlabel("Trading days relative to event")
    ax.set_ylabel("30d ATM IV, change vs event day (vol pts)")
    ax.set_title("Vol-surface behaviour around Indian macro events")
    ax.legend(loc="upper right", fontsize=9)
    return _finish(fig, out_dir / "event_paths.png")


def plot_event_crush(study: pd.DataFrame, out_dir: Path) -> Path:
    """Post-event ATM IV change, one thin column per event."""
    s = study.sort_values("event_date")
    vals = 100 * s.crush.to_numpy()
    labels = [f"{d:%b-%y}\n{t}" for d, t in zip(s.event_date, s.type.str.upper())]
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    x = np.arange(len(s))
    ax.bar(x, vals, width=0.55, color=[SERIES[0] if v <= 0 else SERIES[5] for v in vals],
           linewidth=0, zorder=3)
    for xi, v in zip(x, vals):
        ax.annotate(f"{v:+.1f}", (xi, v), textcoords="offset points",
                    xytext=(0, -11 if v < 0 else 4), ha="center", fontsize=8.5, color=INK_2)
    ax.axhline(0, color=BASELINE, lw=1)
    ax.set_xticks(x, labels, fontsize=8, color=MUTED)
    ax.set_ylabel("ATM IV change, day after vs day before (vol pts)")
    ax.set_title("Post-event implied-vol reset (“IV crush”) by event")
    ax.grid(axis="x", visible=False)
    return _finish(fig, out_dir / "event_crush.png")


def plot_atm_timeseries(metrics: pd.DataFrame, events: list[dict], out_dir: Path) -> Path:
    """30d ATM IV across all downloaded windows with event markers."""
    fig, ax = plt.subplots(figsize=(8.4, 4.0))
    m = metrics.reset_index()
    # windows are disjoint: break the line between them
    gaps = m.trade_date.diff().apply(lambda d: d.days if pd.notna(d) else 0) > 12
    seg = gaps.cumsum()
    for _, chunk in m.groupby(seg):
        ax.plot(chunk.trade_date, 100 * chunk.atm_iv_30d, color=SERIES[0], lw=2,
                solid_capstyle="round", zorder=3)
    for ev in events:
        d = ev["date"] if isinstance(ev["date"], dt.date) else dt.date.fromisoformat(str(ev["date"]))
        ax.axvline(d, color=GRID, lw=1, zorder=1)
    ax.set_ylabel("30d constant-maturity ATM IV (%)")
    ax.set_title("Nifty 30d ATM implied vol across event windows (grey rules = events)")
    fig.autofmt_xdate(rotation=0, ha="center")
    return _finish(fig, out_dir / "atm_iv_timeseries.png")
