"""Independent checks for every Stage 1 collector output.

Run from battery_data_collectors/:

    ..\\.venv\\Scripts\\python.exe verify.py

The checks below are intentionally separate from the collectors: they encode
the confirmed reference values and invariants we expect to see, then fail loudly
if a re-run or a source change breaks them. Nothing here changes any data file.
"""
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
EXT = ROOT / "data" / "external"
REF = ROOT / "reference"

FAILURES = []
CHECK_COUNT = 0


def check(condition, message):
    global CHECK_COUNT
    CHECK_COUNT += 1
    if not condition:
        FAILURES.append(message)


def load(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def fnum(value, default=None):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def month_delta(a_iso, b_iso):
    """Whole months from a (YYYY-MM) to b (YYYY-MM)."""
    return (int(b_iso[:4]) - int(a_iso[:4])) * 12 + int(b_iso[5:7]) - int(a_iso[5:7])


def close(a, b, tol=5e-4):
    return abs(a - b) <= tol


# ---------------------------------------------------------------------------
# 1. Raw manifest integrity
# ---------------------------------------------------------------------------
def verify_manifest():
    manifest_path = RAW / "manifest.csv"
    check(manifest_path.exists(), "manifest.csv exists")
    rows = load(manifest_path)
    check(len(rows) > 0, "manifest has rows")
    check(list(rows[0].keys()) == ["file", "url", "sha256", "collected_at"],
          "manifest columns are file,url,sha256,collected_at")

    triples = set()
    latest = {}
    for i, r in enumerate(rows, 2):
        name = r["file"]
        path = RAW / name
        check(bool(name) and path.is_file(), f"manifest line {i}: file exists ({name!r})")
        check(bool(r["url"]), f"manifest line {i}: url non-empty ({name})")
        check(bool(r["collected_at"]), f"manifest line {i}: collected_at non-empty ({name})")
        triple = (r["file"], r["url"], r["sha256"])
        check(triple not in triples, f"manifest duplicate triple line {i}: {name}")
        triples.add(triple)
        latest[name] = r
    # The manifest is append-only history; the on-disk copy must match the
    # most recent logged download for that filename.
    for name, r in latest.items():
        path = RAW / name
        if path.is_file():
            check(sha256_file(path) == r["sha256"],
                  f"manifest latest hash matches on-disk file ({name})")
    return latest


def verify_output_raw_refs(manifest_latest):
    """Every output row with raw_file/source_file + sha must match disk & manifest."""
    for path in sorted(EXT.glob("*.csv")):
        rows = load(path)
        if not rows:
            continue
        cols = rows[0].keys()
        file_col = next((c for c in ("raw_file", "source_file") if c in cols), None)
        sha_col = next((c for c in ("raw_sha256", "source_sha256") if c in cols), None)
        if not (file_col and sha_col):
            continue
        for r in rows:
            name, sha = r[file_col], r[sha_col]
            if not name:
                continue  # e.g. legacy KE load-shedding rows have no cached raw file
            p = RAW / name
            check(name in manifest_latest, f"{path.name}: {name} in manifest")
            check(p.is_file(), f"{path.name}: {name} exists on disk")
            if p.is_file():
                disk = sha256_file(p)
                check(disk == sha, f"{path.name}: raw_sha256 matches disk ({name})")
                if name in manifest_latest:
                    check(manifest_latest[name]["sha256"] == disk,
                          f"{path.name}: manifest hash matches disk ({name})")
            check(bool(r.get("collected_at", "")), f"{path.name}: collected_at set ({name})")


# ---------------------------------------------------------------------------
# 2. NEPRA XWDISCO monthly FCA
# ---------------------------------------------------------------------------
EXPECTED_XWDISCO_MONTHS = (
    ["2023-11", "2023-12", "2024-01", "2024-02", "2024-03"]
    + [f"2024-{m:02d}" for m in range(5, 13)]
    + [f"2025-{m:02d}" for m in range(1, 13)]
    + [f"2026-{m:02d}" for m in range(1, 11)]
)


def verify_xwdisco():
    rows = load(EXT / "nepra_fca.csv")
    check(len(rows) == 35, f"nepra_fca.csv has 35 rows (got {len(rows)})")
    months = [r["consumption_month_iso"] for r in rows]
    check(months == EXPECTED_XWDISCO_MONTHS,
          "nepra_fca.csv months: Nov2023-Mar2024 + May2024-Oct2026, no Apr2024")
    check(len(set(months)) == len(months), "nepra_fca.csv consumption months unique")

    for r in rows:
        tag = r["consumption_month_iso"]
        a, ref, fca = fnum(r["actual"]), fnum(r["reference"]), fnum(r["fca_rs_per_kwh"])
        check(None not in (a, ref, fca), f"XWDISCO {tag}: actual/reference/fca numeric")
        if None not in (a, ref, fca):
            check(abs((a - ref) - fca) <= 0.0015,
                  f"XWDISCO {tag}: actual - reference == fca ({a}-{ref} vs {fca})")
        check(month_delta(tag, r["billed_in_iso"]) == 2,
              f"XWDISCO {tag}: billed_in = consumption + 2 months")
        # Decision date is either in the billing month or the month just before it.
        dm = month_delta(r["decision_date"][:7], r["billed_in_iso"])
        check(dm in (0, 1), f"XWDISCO {tag}: decision month near billed month (delta {dm})")
        expected_ke = "True" if tag >= "2025-07" else "False"
        check(r["applies_to_ke"] == expected_ke,
              f"XWDISCO {tag}: applies_to_ke={expected_ke}")
        check(r["status"].startswith("parsed"), f"XWDISCO {tag}: status parsed")
        check("arithmetic" in r["verification_status"],
              f"XWDISCO {tag}: verification_status mentions arithmetic")
        if r["claimed_fca"]:
            ca, cr, cf = fnum(r["claimed_actual"]), fnum(r["claimed_reference"]), fnum(r["claimed_fca"])
            check(None not in (ca, cr, cf), f"XWDISCO {tag}: claimed triplet numeric")
            if None not in (ca, cr, cf):
                check(abs((ca - cr) - cf) <= 0.0015,
                      f"XWDISCO {tag}: claimed actual - reference == claimed fca")
            check(bool(r["claimed_page"]), f"XWDISCO {tag}: claimed_page set")

    by_month = {r["consumption_month"]: r for r in rows}
    # Edge cases previously confirmed from the official notifications.
    mar24 = by_month.get("March 2024")
    check(mar24 is not None and close(fnum(mar24["actual"]), 9.2789)
          and close(fnum(mar24["reference"]), 6.4417)
          and close(fnum(mar24["fca_rs_per_kwh"]), 2.8372),
          "XWDISCO March 2024 repaired actual 9.2789 / 6.4417 / 2.8372")
    jan25 = by_month.get("January 2025")
    check(jan25 is not None and close(fnum(jan25["fca_rs_per_kwh"]), -2.124),
          "XWDISCO January 2025 FCA -2.124")
    oct26 = by_month.get("October 2026")
    check(oct26 is not None and close(fnum(oct26["fca_rs_per_kwh"]), 2.4155)
          and oct26["separately_charged"] == "False"
          and "FFCA" in oct26["note"],
          "XWDISCO October 2026: FCA 2.4155 but not separately charged (FFCA applies)")

    # Independent reference file (May-Oct 2026 press/official checks).
    ref_rows = load(REF / "verified_fca.csv")
    check(len(ref_rows) == 6, "verified_fca.csv has 6 reference rows")
    for ref in ref_rows:
        got = by_month.get(ref["consumption_month"])
        check(got is not None, f"verified_fca {ref['consumption_month']}: row exists")
        if not got:
            continue
        check(close(fnum(got["fca_rs_per_kwh"]), float(ref["fca_rs_per_kwh"])),
              f"verified_fca {ref['consumption_month']}: rate matches ({ref['fca_rs_per_kwh']})")
        if ref["consumption_month"] == "October 2026":
            check(got["separately_charged"] == "False",
                  "verified_fca October 2026: marked not separately charged")
        else:
            check(got["billed_in"] == ref["billed_in"],
                  f"verified_fca {ref['consumption_month']}: billed_in matches")


# ---------------------------------------------------------------------------
# 3. NEPRA forward-looking FCA (FFCA) Oct-Dec 2026
# ---------------------------------------------------------------------------
def verify_ffca():
    rows = load(EXT / "nepra_ffca.csv")
    check(len(rows) == 3, f"nepra_ffca.csv has 3 rows (got {len(rows)})")
    expected = [
        ("October 2026", "2026-10", "December 2026", "2026-12"),
        ("November 2026", "2026-11", "January 2027", "2027-01"),
        ("December 2026", "2026-12", "February 2027", "2027-02"),
    ]
    for r, (cm, cm_iso, bm, bm_iso) in zip(rows, expected):
        tag = r["consumption_month_iso"]
        check(r["consumption_month"] == cm and tag == cm_iso,
              f"FFCA {tag}: consumption month {cm}")
        check(r["billed_in"] == bm and r["billed_in_iso"] == bm_iso,
              f"FFCA {tag}: billed in {bm}")
        check(close(fnum(r["fca_rs_per_kwh"]), 2.86),
              f"FFCA {tag}: rate 2.86")
        check("K-Electric" in r["scope"], f"FFCA {tag}: scope includes K-Electric")
        for word in ("lifeline", "EVCS", "pre-paid"):
            check(word.lower() in r["exclusions"].lower(),
                  f"FFCA {tag}: exclusions mention {word}")
        check(r["includes_incremental_consumption_package"] == "True",
              f"FFCA {tag}: includes incremental consumption package")
        check(r["decision_date"] == "2026-12-08", f"FFCA {tag}: decision date")
        check(r["sro"] == "2353(I)/2026", f"FFCA {tag}: SRO 2353(I)/2026")

    # Compare with the curated facts file.
    facts = load(REF / "other_facts.csv")
    fact = next((r for r in facts if r["item"].startswith("Forward-looking FCA")), None)
    check(fact is not None, "other_facts.csv has FFCA fact")
    if fact:
        rate = fnum(fact["value"].split()[0])
        check(close(rate, 2.86), "other_facts FFCA value parses as 2.86")
        for r in rows:
            check(close(fnum(r["fca_rs_per_kwh"]), rate),
                  f"FFCA {r['consumption_month_iso']}: matches other_facts.csv")


# ---------------------------------------------------------------------------
# 4. K-Electric FCA (monthly + staggered recovery)
# ---------------------------------------------------------------------------
EXPECTED_KE_MONTHLY = {
    "2024-04": (-1.6716, "2024-07", "978(I)/2024"),
    "2024-05": (2.5934, "2024-10", "1277(I)/2024"),
    "2024-06": (3.1688, "2024-11", "1277(I)/2024"),
    "2024-07": (3.0362, "2024-12", "1652(I)/2024"),
    "2024-08": (0.4013, "2025-01", "1737(I)/2024"),
    "2024-09": (-0.1758, "2024-12", ""),
    "2024-10": (-0.4919, "2025-01", "06(I)/2025"),
    "2024-11": (-1.23, "2025-02", "146(I)/2025"),
    "2024-12": (-3.00, "2025-03", "259(I)/2025"),
    "2025-01": (-3.0218, "2025-04", "487(I)/2025"),
    "2025-02": (-3.6396, "2025-05", "767(I)/2025"),
    "2025-03": (-2.9898, "2025-06", "1045(I)/2025"),
}
EXPECTED_KE_STAGGERED = {
    "2023-07": 1.7111, "2023-08": 0.6608, "2023-09": 1.3946,
    "2023-10": 4.4941, "2023-11": 1.7704, "2023-12": 0.7930,
    "2024-01": 2.9696, "2024-02": -1.8180, "2024-03": -1.9716,
}
EXPECTED_KE_RECOVERY = {
    "2024-06": (2.6761, ["2023-10", "2024-02"]),
    "2024-07": (3.1057, ["2023-07", "2023-09"]),
    "2024-08": (3.2242, ["2023-08", "2023-11", "2023-12"]),
    "2024-09": (0.9980, ["2024-01", "2024-03"]),
}


def verify_ke():
    rows = load(EXT / "nepra_fca_ke.csv")
    check(len(rows) == 21, f"nepra_fca_ke.csv has 21 rows (got {len(rows)})")
    check(len({r["consumption_month_iso"] for r in rows}) == 21,
          "nepra_fca_ke.csv consumption months unique")
    by_iso = {r["consumption_month_iso"]: r for r in rows}

    monthly = [r for r in rows if r["status"] != "staggered_recovery"]
    staggered = [r for r in rows if r["status"] == "staggered_recovery"]
    check(len(monthly) == 12, f"KE monthly rows = 12 (got {len(monthly)})")
    check(len(staggered) == 9, f"KE staggered rows = 9 (got {len(staggered)})")
    check({r["consumption_month_iso"] for r in staggered} == set(EXPECTED_KE_STAGGERED),
          "KE staggered months Jul2023-Mar2024")

    for iso, (rate, billed_iso, sro) in EXPECTED_KE_MONTHLY.items():
        r = by_iso.get(iso)
        check(r is not None, f"KE {iso}: row exists")
        if not r:
            continue
        check(r["status"] == "parsed", f"KE {iso}: status parsed")
        check(close(fnum(r["fca_rs_per_kwh"]), rate, 5e-4),
              f"KE {iso}: rate {rate} (got {r['fca_rs_per_kwh']})")
        check(r["billed_in_iso"] == billed_iso,
              f"KE {iso}: billed_in_iso {billed_iso} (got {r['billed_in_iso']})")
        check(month_delta(iso, r["billed_in_iso"]) in (3, 5),
              f"KE {iso}: billing lag is 3 or 5 months")
        check(r["sro"] == sro, f"KE {iso}: SRO {sro!r} (got {r['sro']!r})")
        check("K-Electric" in r["scope"], f"KE {iso}: scope K-Electric only")
        # The notification value is the billed rate; worked-out body value is separate.
        if iso in ("2024-11", "2024-12", "2025-01", "2025-02", "2025-03"):
            check(bool(r["worked_out_fca_rs_per_kwh"]),
                  f"KE {iso}: worked-out FCA recorded separately")
            check(r["provisional"] == "yes", f"KE {iso}: provisional flag yes")

    for iso, expected in EXPECTED_KE_STAGGERED.items():
        r = by_iso.get(iso)
        check(r is not None, f"KE staggered {iso}: row exists")
        if not r:
            continue
        check(r["decision_type"] == "multi_month_staggered",
              f"KE staggered {iso}: decision_type")
        check(r["fca_rs_per_kwh"] == "",
              f"KE staggered {iso}: no single billed rate in fca_rs_per_kwh")
        check(close(fnum(r["worked_out_fca_rs_per_kwh"]), expected, 5e-4),
              f"KE staggered {iso}: worked-out {expected} (got {r['worked_out_fca_rs_per_kwh']})")
        check("staggered" in r["billed_in"].lower(),
              f"KE staggered {iso}: billed_in describes staggered recovery")
        check(r["sro"] == "811(I)/2024", f"KE staggered {iso}: SRO 811(I)/2024")

    # Recovery rows: arithmetic must equal the sum of their component months.
    rec = load(EXT / "nepra_fca_ke_recovery.csv")
    check(len(rec) == 4, f"nepra_fca_ke_recovery.csv has 4 rows (got {len(rec)})")
    for r in rec:
        iso = r["recovery_month_iso"]
        check(iso in EXPECTED_KE_RECOVERY, f"KE recovery {iso}: expected month")
        if iso not in EXPECTED_KE_RECOVERY:
            continue
        expected_rate, components = EXPECTED_KE_RECOVERY[iso]
        check(close(fnum(r["fca_rs_per_kwh"]), expected_rate),
              f"KE recovery {iso}: rate {expected_rate} (got {r['fca_rs_per_kwh']})")
        check(r["arithmetic_verified"] == "True", f"KE recovery {iso}: arithmetic_verified")
        total = sum(EXPECTED_KE_STAGGERED[c] for c in components)
        check(close(total, expected_rate, 5e-4),
              f"KE recovery {iso}: components sum to {expected_rate}")
        check(r["consumption_months"] == " + ".join(
            by_iso[c]["consumption_month"] for c in components),
            f"KE recovery {iso}: component month names match")
        check(r["sro"] == "811(I)/2024", f"KE recovery {iso}: SRO")


# ---------------------------------------------------------------------------
# 5. NEPRA decisions index
# ---------------------------------------------------------------------------
def verify_decisions():
    rows = load(EXT / "nepra_decisions.csv")
    check(len(rows) == 51, f"nepra_decisions.csv has 51 rows (got {len(rows)})")
    groups = Counter((r["group"], r["category"]) for r in rows)
    expected = {
        ("XWDISCO", "monthly_fca"): 35,
        ("XWDISCO", "ffca_decision"): 1,
        ("XWDISCO", "ffca_sro"): 1,
        ("K-Electric", "monthly_fca_multi_month"): 1,
        ("K-Electric", "monthly_fca"): 10,
        ("K-Electric", "monthly_fca_combined"): 1,
        ("K-Electric", "corrigendum"): 1,
        ("K-Electric", "monthly_fca_superseded"): 1,
    }
    check(dict(groups) == expected, f"nepra_decisions.csv groups match expected: {dict(groups)}")
    check(all(r["used_for_parse"] in ("yes", "no") for r in rows),
          "nepra_decisions.csv used_for_parse yes/no")
    check(all(r["url"] for r in rows), "nepra_decisions.csv every row has url")
    check(sum(1 for r in rows if r["used_for_parse"] == "yes") == 49,
          "nepra_decisions.csv 49 rows used_for_parse=yes (51 minus corrigendum & superseded)")
    # XWDISCO monthly decision months must cover the XWDISCO FCA table exactly.
    fca_months = {r["consumption_months"] for r in rows
                  if r["group"] == "XWDISCO" and r["category"] == "monthly_fca"}
    check(len(fca_months) == 35, "nepra_decisions.csv 35 distinct XWDISCO monthly months")


# ---------------------------------------------------------------------------
# 6. Weather
# ---------------------------------------------------------------------------
def verify_weather():
    rows = load(EXT / "weather_daily.csv")
    check(len(rows) == 8975, f"weather_daily.csv has 8975 rows (got {len(rows)})")
    cities = ["Karachi", "Lahore", "Islamabad", "Peshawar", "Quetta"]
    per_city = Counter(r["city"] for r in rows)
    check(all(per_city.get(c) == 1795 for c in cities) and len(per_city) == 5,
          f"weather_daily.csv 5 cities x 1795 days (got {dict(per_city)})")
    dates = sorted({r["date"] for r in rows})
    check(dates[0] == "2022-01-01" and dates[-1] == "2026-11-30",
          "weather_daily.csv dates 2022-01-01..2026-11-30")
    check(len(dates) == 1795, "weather_daily.csv 1795 distinct dates")
    for r in rows:
        tavg, tmax, tmin, rain = (fnum(r[k]) for k in ("avg_temp", "max_temp", "min_temp", "rain_mm"))
        check(None not in (tavg, tmax, tmin, rain),
              f"weather {r['city']} {r['date']}: numeric values present")
        if None in (tavg, tmax, tmin, rain):
            continue
        check(-15 <= tavg <= 55 and -20 <= tmin <= tmax <= 55,
              f"weather {r['city']} {r['date']}: plausible temperatures")
        check(rain >= 0, f"weather {r['city']} {r['date']}: rain >= 0")

    cross = load(EXT / "weather_crosscheck.csv")
    check(len(cross) == 295, f"weather_crosscheck.csv has 295 rows (got {len(cross)})")
    flags = Counter(r["flag"] for r in cross)
    check(flags.get("ok") == 259 and flags.get("REVIEW") == 36,
          f"weather_crosscheck flags 259 ok / 36 REVIEW (got {dict(flags)})")
    check({r["city"] for r in cross} == set(cities), "weather_crosscheck 5 cities")
    check(len({r["month"] for r in cross}) == 59,
          "weather_crosscheck 59 months (2022-01..2026-11)")
    for r in cross:
        om, nasa, diff = fnum(r["open_meteo"]), fnum(r["nasa_power"]), fnum(r["diff_c"])
        check(None not in (om, nasa, diff), f"weather_crosscheck {r['city']} {r['month']}: numeric")
        if None not in (om, nasa, diff):
            check(abs((om - nasa) - diff) <= 0.011,
                  f"weather_crosscheck {r['city']} {r['month']}: diff = open_meteo - nasa")


# ---------------------------------------------------------------------------
# 7. Load-shedding
# ---------------------------------------------------------------------------
def verify_loadshedding():
    expected_counts = {
        "iesco_loadshed.csv": 6630, "lesco_loadshed.csv": 2281,
        "pesco_loadshed.csv": 1166, "qesco_loadshed.csv": 138,
        "ke_loadshed.csv": 1202, "loadshedding_combined.csv": 11417,
        "loadshedding_summary.csv": 5,
    }
    tables = {}
    for name, n in expected_counts.items():
        rows = load(EXT / name)
        tables[name] = rows
        check(len(rows) == n, f"{name} has {n} rows (got {len(rows)})")

    combined = tables["loadshedding_combined.csv"]
    grain = Counter((r["utility"], r["record_grain"]) for r in combined)
    expected_grain = {
        ("IESCO", "iesco_feeder_tier"): 6630,
        ("LESCO", "lesco_feeder"): 2281,
        ("PESCO", "pesco_feeder"): 1166,
        ("QESCO", "qesco_feeder"): 138,
        ("K-Electric", "ke_feeder_cycle"): 1202,
    }
    check(dict(grain) == expected_grain,
          f"loadshedding_combined grains/counts match (got {dict(grain)})")
    check(len(combined) == sum(expected_grain.values()),
          "loadshedding_combined = sum of utility tables")
    check(all(r["source_url"] for r in combined),
          "loadshedding_combined every row has source_url")
    for r in combined:
        if r["computed_hours"] != "":
            v = fnum(r["computed_hours"])
            check(v is not None and v >= 0,
                  f"loadshedding_combined {r['utility']}: computed_hours non-negative")
        if r["stated_hours"] != "":
            v = fnum(r["stated_hours"])
            if v is None:
                # QESCO status rows put text such as '-', 'PTW' in the hours column;
                # the collector keeps it and flags it instead of inventing a number.
                check(bool(r["flags"]),
                      f"loadshedding_combined {r['utility']}: non-numeric stated_hours flagged")
            else:
                check(v >= 0,
                      f"loadshedding_combined {r['utility']}: stated_hours non-negative")
        if r["utility"] == "K-Electric":
            check("legacy_ke" in r["flags"],
                  "loadshedding_combined KE rows flagged as legacy summary")
    # Legacy KE table stays untouched and separate from the normalized utilities.
    ke = tables["ke_loadshed.csv"]
    check(list(ke[0].keys()) == ["effective_from", "feeder_and_grid", "cycles",
                                 "scheduled_hours_per_day", "source_url"],
          "ke_loadshed.csv legacy schema preserved")
    check(len({r["effective_from"] for r in ke}) == 2,
          "ke_loadshed.csv covers 2 effective dates")

    qesco = tables["qesco_loadshed.csv"]
    row_types = Counter(r["row_type"] for r in qesco)
    check(row_types == {"timed": 74, "status": 58, "blank": 6},
          f"qesco row_type 74 timed / 58 status / 6 blank (got {dict(row_types)})")
    for r in qesco:
        if r["row_type"] == "timed":
            check(fnum(r["computed_hours"]) is not None,
                  f"qesco timed row p{r['page']}: computed_hours numeric")
        check(r["feeder_name"] != "" or r["row_type"] == "blank",
              f"qesco row p{r['page']}: non-blank rows have feeder name")

    summary = {r["utility"]: r for r in tables["loadshedding_summary.csv"]}
    check(set(summary) == {"IESCO", "LESCO", "PESCO", "QESCO", "K-Electric"},
          "loadshedding_summary has 5 utilities")
    for util, grain_name, n in [
        ("IESCO", "iesco_feeder_tier", 6630), ("LESCO", "lesco_feeder", 2281),
        ("PESCO", "pesco_feeder", 1166), ("QESCO", "qesco_feeder", 138),
        ("K-Electric", "ke_feeder_cycle", 1202),
    ]:
        s = summary.get(util)
        check(s is not None and s["record_grain"] == grain_name and int(s["rows"]) == n,
              f"loadshedding_summary {util}: grain and row count")
    check(int(summary["QESCO"]["status_rows"]) == 58
          and int(summary["QESCO"]["blank_time_rows"]) == 6,
          "loadshedding_summary QESCO status/blank counts")


# ---------------------------------------------------------------------------
# 8. FBR customs duty + concessions
# ---------------------------------------------------------------------------
EXPECTED_DUTY = {
    "2025-26": {
        "8506.1000": 10.0, "8506.3000": 10.0, "8506.4000": 10.0,
        "8506.5000": 0.0, "8506.6000": 10.0, "8506.8000": 10.0,
        "8506.9010": 0.0, "8506.9090": 0.0,
        "8507.1010": 35.0, "8507.1020": 35.0, "8507.1090": 35.0,
        "8507.2000": 20.0, "8507.3000": 10.0, "8507.5000": 10.0,
        "8507.6000": 10.0, "8507.8000": 10.0, "8507.9000": 10.0,
    },
    "2026-27": {
        "8506.1000": 10.0, "8506.3000": 10.0, "8506.4000": 10.0,
        "8506.5000": 0.0, "8506.6000": 10.0, "8506.8000": 10.0,
        "8506.9010": 0.0, "8506.9090": 0.0,
        "8507.1010": 25.0, "8507.1020": 25.0, "8507.1090": 25.0,
        "8507.2000": 20.0, "8507.3000": 10.0, "8507.5000": 10.0,
        "8507.6000": 10.0, "8507.8000": 10.0, "8507.9000": 10.0,
    },
}


def verify_fbr():
    duties = load(EXT / "fbr_battery_import_duties.csv")
    check(len(duties) == 34, f"fbr_battery_import_duties.csv has 34 rows (got {len(duties)})")
    check(len({(r["fiscal_year"], r["pct_code"]) for r in duties}) == 34,
          "FBR duties unique per fiscal year + PCT code")
    for r in duties:
        fy, code = r["fiscal_year"], r["pct_code"]
        want = EXPECTED_DUTY.get(fy, {}).get(code)
        check(want is not None and close(fnum(r["customs_duty_pct"]), want),
              f"FBR duty {fy} {code}: {want} (got {r['customs_duty_pct']})")
        check(r["page_number"] == "244", f"FBR duty {fy} {code}: page 244")
        check("CD" in r["note"] or "customs duty" in r["note"].lower(),
              f"FBR duty {fy} {code}: note limits scope to customs duty")
        check(r["hs_heading"] == code[:2] + "." + code[2:4],
              f"FBR duty {fy} {code}: hs_heading matches code")
    for fy in ("2025-26", "2026-27"):
        got = {r["pct_code"]: fnum(r["customs_duty_pct"])
               for r in duties if r["fiscal_year"] == fy}
        check(got == EXPECTED_DUTY[fy], f"FBR duty {fy}: complete expected rate map")
    # 8507.1010/1020 descriptions span continuation lines and must be complete.
    for r in duties:
        if r["pct_code"] in ("8507.1010", "8507.1020"):
            check("vehicles of" in r["description"] and "87." in r["description"],
                  f"FBR duty {r['fiscal_year']} {r['pct_code']}: continuation text captured")

    conc = load(EXT / "fbr_battery_concessions.csv")
    check(len(conc) == 26, f"fbr_battery_concessions.csv has 26 rows (got {len(conc)})")
    check(len({(r["fiscal_year"], r["part"], r["item_ref"]) for r in conc}) == 26,
          "FBR concessions unique per fiscal year + part + item")
    for fy in ("2025-26", "2026-27"):
        sub = [r for r in conc if r["fiscal_year"] == fy]
        check(len(sub) == 13, f"FBR concessions {fy}: 13 curated rows (got {len(sub)})")
        check(all(r["verification_status"] == "verified_against_official_pdf_page_text"
                  for r in sub), f"FBR concessions {fy}: verification status")
        check(all(int(r["page_number"]) > 0 for r in sub),
              f"FBR concessions {fy}: page numbers positive")
        ref = next((r for r in sub if r["item_ref"] == "143"), None)
        check(ref is not None and ref["pct_codes"] == "8507.6000"
              and ref["customs_duty_pct"] == "0%",
              f"FBR concessions {fy}: Part-III item 143 lithium-ion cells 0%")
        pv = next((r for r in sub if r["item_ref"] == "22(viii)"), None)
        check(pv is not None and "8507.0000" in pv["pct_codes"],
              f"FBR concessions {fy}: PV module row records 8507.0000 as printed")
        ev_rows = [r for r in sub if r["part"].startswith("Part-V(A)")]
        check(len(ev_rows) >= 3, f"FBR concessions {fy}: EV rows present")
    anomaly = [r for r in conc if r["fiscal_year"] == "2025-26"
               and r["part"] == "Part-III" and r["item_ref"] == "110"]
    check(len(anomaly) == 1 and anomaly[0]["customs_duty_pct"] == "8%"
          and "8506.5000" in anomaly[0]["pct_codes"]
          and "flagged" in anomaly[0]["note"].lower(),
          "FBR concessions FY2025-26 item 110 printed 8% flagged as anomaly")
    check(not any(r["fiscal_year"] == "2026-27" and r["item_ref"] == "110" for r in conc),
          "FBR concessions FY2026-27 has no item 110 row")


# ---------------------------------------------------------------------------
# 9. Policy / subsidy events and budget allocations
# ---------------------------------------------------------------------------
def verify_policy():
    events = load(EXT / "policy_subsidy_events.csv")
    check(len(events) == 17, f"policy_subsidy_events.csv has 17 rows (got {len(events)})")
    ids = [r["event_id"] for r in events]
    check(len(set(ids)) == len(ids), "policy events unique event_id")
    for r in events:
        for col in ("policy_name", "policy_type", "status", "verification_status",
                    "source_url", "raw_file", "raw_sha256", "collected_at"):
            check(bool(r[col]), f"policy event {r['event_id']}: {col} non-empty")
    by_id = {r["event_id"]: r for r in events}
    ffca = by_id.get("ffca_xwdisco_ke_oct_dec_2026")
    check(ffca is not None and ffca["amount_or_rate"] == "2.86"
          and ffca["policy_type"] == "fuel_charges_adjustment",
          "policy event FFCA rate 2.86 matches nepra_ffca.csv")
    sro547 = by_id.get("prosumer_regulations_amendment_sro547")
    check(sro547 is not None
          and sro547["verification_status"].startswith("manually_read_from_rendered_official_pdf_scan"),
          "policy event SRO 547 marked as manually read from scan")
    check(sro547 is not None and sro547["announced_date"] == "2026-04-02"
          and sro547["effective_from"] == "2026-02-09",
          "policy event SRO 547 announced/effective dates")
    qta = by_id.get("qta_q2_cy2026_sep_nov_2026")
    check(qta is not None and qta["amount_or_rate"] == "0.5194",
          "policy event Q2 CY2026 quarterly adjustment 0.5194")
    budget_events = [r for r in events if r["event_id"].startswith("budget_")]
    check(len(budget_events) == 8, "policy events include 8 budget allocation rows (4 per FY)")
    check(all(r["status"] == "budgeted_not_verified_disbursed" for r in budget_events),
          "budget events marked budgeted_not_verified_disbursed")

    budget = load(EXT / "policy_budget_subsidies.csv")
    check(len(budget) == 18, f"policy_budget_subsidies.csv has 18 rows (got {len(budget)})")
    check(Counter(r["budget_document_fiscal_year"] for r in budget)
          == {"2025-26": 9, "2026-27": 9},
          "budget subsidies 9 lines per fiscal year")
    # Key Table 12 values checked against the printed budget books.
    checks = {
        ("2025-26", "Subsidy to Power Sector (WAPDA/PEPCO/KESC)"): ("1190000", "1190000", "1036136"),
        ("2025-26", "Subsidies for Inter-DISCO Tariff Differential"): ("276000", "276000", "249136"),
        ("2025-26", "Subsidies to K-Electric for Tariff Differential"): ("174000", "174000", "125000"),
        ("2025-26", "Subsidy-Incentive on Electric Vehicle Scheme"): ("-", "-", "9000"),
        ("2026-27", "Subsidy to Power Sector (WAPDA/PEPCO/KESC)"): ("1036136", "893136", "830000"),
        ("2026-27", "Subsidies for Inter-DISCO Tariff Differential"): ("249136", "249136", "248000"),
        ("2026-27", "Subsidies to K-Electric for Tariff Differential"): ("125000", "125000", "163000"),
        ("2026-27", "Subsidy-Incentive on Electric Vehicle Scheme"): ("9000", "9000", "8000"),
    }
    got = {(r["budget_document_fiscal_year"], r["line_item"]):
           (r["prior_year_budget_rs_million"], r["prior_year_revised_rs_million"],
            r["budget_year_rs_million"]) for r in budget}
    for key, want in checks.items():
        check(got.get(key) == want, f"budget {key[0]} {key[1]}: {want} (got {got.get(key)})")
    check(all("not verified disbursement" in r["note"] for r in budget),
          "budget rows note that figures are allocations, not disbursements")
    # Budget events carry the same budget-year amount as the budget table.
    for r in budget_events:
        fy = r["event_id"].rsplit("fy", 1)[1]
        slug_to_item = {
            "power_sector_total": "Subsidy to Power Sector (WAPDA/PEPCO/KESC)",
            "inter_disco_tds": "Subsidies for Inter-DISCO Tariff Differential",
            "ke_tds": "Subsidies to K-Electric for Tariff Differential",
            "ev_scheme": "Subsidy-Incentive on Electric Vehicle Scheme",
        }
        slug = r["event_id"][len("budget_"):].rsplit("_fy", 1)[0]
        item = slug_to_item.get(slug)
        check(item is not None and got.get((fy, item), (None, None, None))[2] == r["amount_or_rate"],
              f"budget event {r['event_id']}: amount matches budget table")


# ---------------------------------------------------------------------------
# 10. UN Comtrade imports
# ---------------------------------------------------------------------------
COMTRADE_FIELDS = [
    "year", "hs_code", "product", "import_value_usd", "net_weight_kg", "quantity",
    "is_qty_estimated", "alt_qty", "alt_qty_unit_code", "is_alt_qty_estimated",
    "is_net_weight_estimated", "gross_weight_kg", "is_gross_weight_estimated",
    "cif_value_usd", "fob_value_usd", "legacy_estimation_flag", "is_reported",
    "is_aggregate", "qty_unit_code",
]


def verify_comtrade():
    rows = load(EXT / "battery_imports.csv")
    check(len(rows) == 44, f"battery_imports.csv has 44 rows (got {len(rows)})")
    check(list(rows[0].keys()) == COMTRADE_FIELDS,
          "battery_imports.csv keeps legacy columns first, then API flags")
    keys = {(r["hs_code"], r["year"]) for r in rows}
    codes = {"850650", "850710", "850720", "850760"}
    years = {str(y) for y in range(2015, 2026)}
    check(keys == {(c, y) for c in codes for y in years},
          "battery_imports.csv has one row per 4 codes x 2015-2025")
    for r in rows:
        check(r["year"] in years and r["hs_code"] in codes,
              f"comtrade {r['hs_code']} {r['year']}: in scope")
        val = fnum(r["import_value_usd"])
        qty = fnum(r["quantity"])
        check(val is not None and val > 0,
              f"comtrade {r['hs_code']} {r['year']}: import value positive")
        check(qty is not None and qty > 0,
              f"comtrade {r['hs_code']} {r['year']}: quantity positive")
        check(r["is_reported"] in ("True", "False")
              and r["is_aggregate"] in ("True", "False"),
              f"comtrade {r['hs_code']} {r['year']}: boolean flags preserved")

    probe = next((r for r in rows if r["hs_code"] == "850650" and r["year"] == "2024"), None)
    check(probe is not None
          and close(fnum(probe["import_value_usd"]), 3708493.285, 0.01)
          and close(fnum(probe["quantity"]), 5840966.0, 0.01)
          and probe["is_net_weight_estimated"] == "True"
          and probe["is_reported"] == "False"
          and probe["is_aggregate"] == "True"
          and probe["legacy_estimation_flag"] == "4",
          "comtrade 850650 2024 matches API probe values/flags")
    old = next((r for r in rows if r["hs_code"] == "850650" and r["year"] == "2015"), None)
    check(old is not None and close(fnum(old["import_value_usd"]), 3528461.0, 0.01),
          "comtrade 850650 2015 import value 3,528,461")

    # Raw JSON cache: 44 files, manifest-listed, hash matches, content matches key.
    for code in sorted(codes):
        for year in sorted(years):
            name = f"comtrade_{code}_{year}.json"
            p = RAW / name
            check(p.is_file(), f"comtrade raw cache exists: {name}")
            if not p.is_file():
                continue
            try:
                data = json.loads(p.read_text(encoding="utf-8")).get("data") or []
            except (ValueError, OSError) as exc:
                check(False, f"comtrade raw JSON readable: {name} ({exc})")
                continue
            check(len(data) >= 1, f"comtrade raw JSON has data: {name}")
            if data:
                check(str(data[0].get("cmdCode")) == code
                      and str(data[0].get("refYear")) == year,
                      f"comtrade raw JSON content matches {code}/{year}")


def main():
    manifest_latest = verify_manifest()
    verify_output_raw_refs(manifest_latest)
    verify_xwdisco()
    verify_ffca()
    verify_ke()
    verify_decisions()
    verify_weather()
    verify_loadshedding()
    verify_fbr()
    verify_policy()
    verify_comtrade()

    print(f"checks run: {CHECK_COUNT}")
    if FAILURES:
        print(f"FAILURES: {len(FAILURES)}")
        for msg in FAILURES[:100]:
            print("  FAIL:", msg)
        if len(FAILURES) > 100:
            print(f"  ... and {len(FAILURES) - 100} more")
        raise SystemExit(1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
