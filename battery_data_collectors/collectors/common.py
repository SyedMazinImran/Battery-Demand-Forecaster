"""Shared download, provenance and CSV helpers."""
import csv
import hashlib
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "external"
HEADERS = {"User-Agent": "battery-demand-forecaster/0.1 (research project)"}


def fetch(url, params=None, tries=3):
    for attempt in range(1, tries + 1):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=60)
            r.raise_for_status()
            return r
        except requests.RequestException:
            if attempt == tries:
                raise
            time.sleep(5 * attempt)


def save_raw(name, response):
    """Keep the original file and log where it came from, so values can be audited."""
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / name
    path.write_bytes(response.content)
    log = RAW / "manifest.csv"
    new = not log.exists()
    with log.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["file", "url", "sha256", "collected_at"])
        w.writerow([name, response.url, hashlib.sha256(response.content).hexdigest(),
                    datetime.now(timezone.utc).isoformat(timespec="seconds")])
    return path


def write_csv(name, rows):
    if not rows:
        print(f"WARNING: no rows for {name}; nothing written")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows -> {OUT / name}")
