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


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def fetch(url, params=None, tries=3, timeout=60, headers=None):
    """GET with a few retries. Raises on HTTP/network failure; never bypasses blocks."""
    for attempt in range(1, tries + 1):
        try:
            r = requests.get(url, params=params, headers=headers or HEADERS, timeout=timeout)
            r.raise_for_status()
            return r
        except requests.RequestException:
            if attempt == tries:
                raise
            time.sleep(5 * attempt)


def _manifest_has(name):
    log = RAW / "manifest.csv"
    if not log.exists():
        return False
    with log.open(newline="", encoding="utf-8") as f:
        return any(row.get("file") == name for row in csv.DictReader(f))


def save_raw(name, response):
    """Keep the original file and log where it came from, so values can be audited.

    The manifest is append-only history, but an identical (file, url, sha256) is not
    logged twice when a collector is re-run unchanged.
    """
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / name
    path.write_bytes(response.content)
    sha = sha256_bytes(response.content)
    url = getattr(response, "url", "")
    log = RAW / "manifest.csv"
    new = not log.exists()
    existing = set()
    if not new:
        with log.open(newline="", encoding="utf-8") as f:
            existing = {(r.get("file"), r.get("url"), r.get("sha256")) for r in csv.DictReader(f)}
    if (name, url, sha) in existing:
        return path
    with log.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["file", "url", "sha256", "collected_at"])
        w.writerow([name, url, sha, datetime.now(timezone.utc).isoformat(timespec="seconds")])
    return path


class Downloaded:
    """Small response-like object for raw files re-used from disk."""

    def __init__(self, content, url):
        self.content = content
        self.url = url
        self.status_code = 200

    def json(self):
        import json
        return json.loads(self.content)


def get_raw(name, url, refresh=False, timeout=120, params=None):
    """Download to data/raw/<name> with manifest logging, or reuse the cached copy.

    Re-use is only allowed when the exact filename is already in the manifest. Pass
    refresh=True to force a fresh request.
    """
    path = RAW / name
    if not refresh and path.exists() and _manifest_has(name):
        return Downloaded(path.read_bytes(), url), path
    r = fetch(url, params=params, timeout=timeout)
    path = save_raw(name, r)
    return r, path


def manifest_info(name):
    """Return the latest manifest record for a raw filename (or {})."""
    log = RAW / "manifest.csv"
    if not log.exists():
        return {}
    found = {}
    with log.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("file") == name:
                found = row
    return found


def write_csv(name, rows, out_dir=None, fieldnames=None):
    if not rows:
        print(f"WARNING: no rows for {name}; nothing written")
        return
    out = Path(out_dir) if out_dir else OUT
    out.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0])
    with (out / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows -> {out / name}")
