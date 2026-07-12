"""Download and parse NSE F&O bhavcopy (UDiFF format) for NIFTY index derivatives.

NSE publishes end-of-day derivative prices as zipped CSVs at a stable archive URL.
Files exist only for trading days; a 404 means holiday/weekend (except special
sessions such as Budget Saturdays, which do have files).
"""

from __future__ import annotations

import datetime as dt
import logging
import time
from pathlib import Path

import pandas as pd
import requests

log = logging.getLogger(__name__)

ARCHIVE_URL = (
    "https://nsearchives.nseindia.com/content/fo/"
    "BhavCopy_NSE_FO_0_0_0_{ymd}_F_0000.csv.zip"
)
HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"}

OPT_COLS = [
    "TradDt", "XpryDt", "StrkPric", "OptnTp", "SttlmPric", "ClsPric",
    "OpnIntrst", "TtlTradgVol", "UndrlygPric",
]
FUT_COLS = ["TradDt", "XpryDt", "SttlmPric", "ClsPric", "OpnIntrst", "UndrlygPric"]


def bhavcopy_path(date: dt.date, raw_dir: Path) -> Path:
    return Path(raw_dir) / f"BhavCopy_NSE_FO_{date:%Y%m%d}.csv.zip"


def download_bhavcopy(
    date: dt.date,
    raw_dir: Path,
    session: requests.Session | None = None,
    retries: int = 3,
    delay: float = 0.4,
) -> Path | None:
    """Fetch one day's bhavcopy into ``raw_dir``. Returns None for non-trading days."""
    out = bhavcopy_path(date, raw_dir)
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    sess = session or requests.Session()
    url = ARCHIVE_URL.format(ymd=f"{date:%Y%m%d}")
    for attempt in range(retries):
        try:
            resp = sess.get(url, headers=HEADERS, timeout=30)
        except requests.RequestException as exc:
            log.warning("%s: %s (attempt %d)", date, exc, attempt + 1)
            time.sleep(2.0 * (attempt + 1))
            continue
        if resp.status_code == 404:
            return None  # holiday / weekend
        if resp.ok and resp.content[:2] == b"PK":  # valid zip
            out.write_bytes(resp.content)
            time.sleep(delay)  # be polite to the archive
            return out
        log.warning("%s: HTTP %d (attempt %d)", date, resp.status_code, attempt + 1)
        time.sleep(2.0 * (attempt + 1))
    return None


def download_window(
    center: dt.date, pad_days: int, raw_dir: Path, session: requests.Session | None = None
) -> list[Path]:
    """Download every available bhavcopy in [center-pad, center+pad] calendar days.

    Weekends are attempted too: NSE runs special sessions on Budget Saturdays.
    """
    sess = session or requests.Session()
    paths = []
    for off in range(-pad_days, pad_days + 1):
        p = download_bhavcopy(center + dt.timedelta(days=off), raw_dir, session=sess)
        if p is not None:
            paths.append(p)
    return paths


def load_nifty(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse one bhavcopy zip -> (options, futures) for the NIFTY index only."""
    df = pd.read_csv(
        path,
        usecols=lambda c: c in set(OPT_COLS) | {"TckrSymb", "FinInstrmTp", "OptnTp"},
        dtype={"StrkPric": float},
    )
    df = df[df["TckrSymb"] == "NIFTY"]
    for col in ("TradDt", "XpryDt"):
        df[col] = pd.to_datetime(df[col]).dt.date
    opts = df[df["FinInstrmTp"] == "IDO"][OPT_COLS].reset_index(drop=True)
    futs = df[df["FinInstrmTp"] == "IDF"][FUT_COLS].reset_index(drop=True)
    return opts, futs


def load_all(raw_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Concatenate every cached bhavcopy in ``raw_dir`` (deduplicated by date)."""
    opts_list, futs_list = [], []
    for path in sorted(Path(raw_dir).glob("BhavCopy_NSE_FO_*.csv.zip")):
        o, f = load_nifty(path)
        opts_list.append(o)
        futs_list.append(f)
    if not opts_list:
        raise FileNotFoundError(f"no bhavcopies found under {raw_dir}")
    opts = pd.concat(opts_list, ignore_index=True).drop_duplicates()
    futs = pd.concat(futs_list, ignore_index=True).drop_duplicates()
    return opts, futs
