"""Compare scraped FCA values with the independently checked reference file."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main():
    scraped = {}
    for r in load(ROOT / "data" / "external" / "nepra_fca.csv"):
        if r["fca_rs_per_kwh"]:
            scraped.setdefault(r["consumption_month"].lower(), []).append(float(r["fca_rs_per_kwh"]))
    manual = ROOT / "data" / "manual" / "fca_manual.csv"  # your hand-entered values; never overwritten
    if manual.exists():
        for r in load(manual):
            scraped.setdefault(r["consumption_month"].lower(), []).append(float(r["fca_rs_per_kwh"]))
    for ref in load(ROOT / "reference" / "verified_fca.csv"):
        want = float(ref["fca_rs_per_kwh"])
        got = scraped.get(ref["consumption_month"].lower())
        status = "MISSING" if not got else "MATCH" if any(abs(g - want) < 5e-4 for g in got) else "MISMATCH"
        print(f"{ref['consumption_month']:16} expected {want:<8} got {got} {status}")


if __name__ == "__main__":
    main()
