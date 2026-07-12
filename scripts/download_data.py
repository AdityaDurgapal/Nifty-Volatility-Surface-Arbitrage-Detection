"""Download NSE F&O bhavcopies for every event window in config/events.yaml."""

import datetime as dt
import sys
from pathlib import Path

import requests
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from volsurface.data import download_window  # noqa: E402

RAW_DIR = ROOT / "data" / "raw"


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "events.yaml").read_text())
    pad = cfg["calendar_pad_days"]
    session = requests.Session()
    total = set()
    for ev in cfg["events"]:
        center = ev["date"] if isinstance(ev["date"], dt.date) else dt.date.fromisoformat(str(ev["date"]))
        paths = download_window(center, pad, RAW_DIR, session=session)
        total.update(p.name for p in paths)
        print(f"{ev['label']:<35} {len(paths):3d} trading days cached")
    print(f"\n{len(total)} unique bhavcopy files in {RAW_DIR}")


if __name__ == "__main__":
    main()
