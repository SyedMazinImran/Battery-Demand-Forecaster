"""DISCO load-management schedules (scheduled, not actual outages).

Collectors:
  IESCO  https://www.iesco.com.pk/load-shedding (Dec-2026 XLSX, six regions)
  LESCO  https://www.lesco.gov.pk/Notice_files/SDLS/CURRENT%20LMP.pdf
  PESCO  https://pesco.com.pk/storage/app/media/lms.pdf
  QESCO  https://www.qesco.com.pk/Shutdown06082026.pdf

Each utility is normalised separately (raw columns kept, arithmetic-derived hours
flagged where they disagree with the printed value), then a common long table
including the legacy K-Electric summary is written.

Usage:
  python -m collectors.loadshedding [--refresh]
"""
import csv
import io
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from urllib.parse import urljoin

import openpyxl
import pdfplumber
from bs4 import BeautifulSoup
from urllib.parse import urlparse

from .common import OUT, fetch, get_raw, manifest_info, save_raw, write_csv

IESCO_INDEX = "https://www.iesco.com.pk/load-shedding"
LESCO_PDF = "https://www.lesco.gov.pk/Notice_files/SDLS/CURRENT%20LMP.pdf"
LESCO_SHUTDOWN = ("https://www.lesco.gov.pk/Notice_files/SDLS/"
                  "APPROVED%20SHUT%20DOWN%20ON%2018-19%20AND%2020-12-2026.pdf")
PESCO_PDF = "https://pesco.com.pk/storage/app/media/lms.pdf"
QESCO_PDF = "https://www.qesco.com.pk/Shutdown06082026.pdf"

PROV_COLS = ["source_file", "source_url", "source_sha256", "collected_at"]


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _prov(name, url=None):
    info = manifest_info(name)
    return {"source_file": name,
            "source_url": info.get("url", url or ""),
            "source_sha256": info.get("sha256", ""),
            "collected_at": info.get("collected_at", _now())}


def _flags(*items):
    return ";".join(x for x in items if x)


def _slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


# --------------------------------------------------------------------------- IESCO
def parse_iesco_page(html):
    soup = BeautifulSoup(html, "lxml")
    out = []
    for a in soup.find_all("a", href=True):
        if not a["href"].lower().split("?")[0].endswith((".xlsx", ".xls")):
            continue
        tr = a.find_parent("tr")
        txt = " ".join((tr.get_text(" ", strip=True) if tr else a.get_text(" ", strip=True)).split())
        m = re.match(r"^(.*?)\s+([A-Z]{3})[- ]?(\d{4})\b", txt)
        if m:
            region, period = m.group(1).strip(), f"{m.group(2)}-{m.group(3)}"
        else:
            region, period = re.sub(r"\s*click to view\s*$", "", txt, flags=re.I).strip(), ""
        out.append({"region": region, "period": period,
                    "url": urljoin(IESCO_INDEX, a["href"])})
    # de-duplicate by url, keep order
    seen, uniq = set(), []
    for r in out:
        if r["url"] not in seen:
            seen.add(r["url"])
            uniq.append(r)
    return uniq


def _code_str(v):
    if v is None:
        return ""
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v).strip()


def parse_iesco_xlsx(content, region, period, prov):
    wb = openpyxl.load_workbook(io.BytesIO(content), read_only=True, data_only=True)
    ws = wb[wb.sheetnames[0]]
    rows = list(ws.iter_rows(values_only=True))
    header_i = next((i for i, r in enumerate(rows)
                     if any(str(c).strip().upper() == "SR.NO" for c in r if c is not None)), None)
    if header_i is None:
        raise ValueError(f"IESCO {region}: header row not found")
    header = [str(c or "") for c in rows[header_i]]
    tiers = {}
    for ci, h in enumerate(header):
        m = re.search(r"(\d+)\s*HR", h, re.I)
        if m:
            tiers[ci] = int(m.group(1))
    if not tiers:
        raise ValueError(f"IESCO {region}: no duration-tier columns")
    out = []
    for r in rows[header_i + 1:]:
        vals = list(r) + [None] * (len(header) - len(r))
        sr = vals[0]
        if sr is None or str(sr).strip() == "":
            continue
        if not re.fullmatch(r"\d+", str(sr).strip()):
            continue
        grid = " ".join(str(vals[1] or "").split())
        feeder = " ".join(str(vals[2] or "").split())
        code = _code_str(vals[3])
        for ci, tier_hrs in sorted(tiers.items()):
            raw = "" if ci >= len(vals) or vals[ci] is None else str(vals[ci]).strip()
            tokens = [t.strip() for t in raw.split(",") if t.strip()]
            slot_re = re.compile(r"^(\d{1,2})--(\d{1,2})$")
            valid, total = True, 0
            for t in tokens:
                m = slot_re.match(t)
                if not m:
                    valid = False
                    continue
                a, b = int(m.group(1)), int(m.group(2))
                if not (0 <= a <= 24 and 0 <= b <= 24):
                    valid = False
                    continue
                total += (b - a) % 24
            fl = []
            if not valid:
                fl.append("invalid_slot_token")
            if len(tokens) != tier_hrs:
                fl.append("slot_count_vs_tier_mismatch")
            if total != tier_hrs:
                fl.append("window_sum_vs_tier_mismatch")
            if code.upper() == "NOT ALLOTED":
                fl.append("non_numeric_feeder_code")
            out.append({
                "utility": "IESCO", "region": region, "period": period,
                "sr_no": str(sr).strip(), "grid_name": grid, "feeder_name": feeder,
                "feeder_code": code, "tier_label": f"{tier_hrs}HR",
                "tier_hours_expected": tier_hrs, "window_count": len(tokens),
                "computed_hours": total, "schedule_raw": raw,
                "flags": _flags(*fl), **prov,
            })
    return out


def collect_iesco(refresh):
    page_r = fetch(IESCO_INDEX, timeout=120)
    save_raw("iesco_load_shedding_page.html", page_r)
    links = parse_iesco_page(page_r.content)
    rows = []
    for l in links:
        base = l["url"].rsplit("/", 1)[-1]
        name = f"iesco_{_slug(l['region'])}_{base}"
        r, _ = get_raw(name, l["url"], refresh=refresh)
        prov = _prov(name, l["url"])
        got = parse_iesco_xlsx(r.content, l["region"], l["period"], prov)
        rows += got
        print(f"IESCO {l['region']}: {len(got)//6} feeders x tiers -> {len(got)} rows")
    return rows


# --------------------------------------------------------------------------- LESCO
def parse_lesco_pdf(content, prov):
    rows = []
    with pdfplumber.open(io.BytesIO(content)) as pdf:
        for pi, p in enumerate(pdf.pages, 1):
            for tab in p.extract_tables():
                for raw in tab:
                    c = [None if x is None else " ".join(x.split()) for x in raw]
                    if not c or not c[0] or not re.fullmatch(r"\d+", c[0]):
                        continue
                    c += [""] * (7 - len(c))
                    s_no, subdiv, grid, feeder, code, cat, timing = c[:7]
                    code = code or ""
                    timing = timing or ""
                    tokens = [t.strip() for t in timing.split(",") if t.strip()]
                    win_re = re.compile(r"^(\d{2})(\d{2})-(\d{2})(\d{2})$")
                    valid, total = True, 0.0
                    if timing.upper() == "NIL" or timing == "":
                        tokens = []
                        is_nil = True
                    else:
                        is_nil = False
                        for t in tokens:
                            m = win_re.match(t)
                            if not m:
                                valid = False
                                continue
                            a = int(m.group(1)) * 60 + int(m.group(2))
                            b = int(m.group(3)) * 60 + int(m.group(4))
                            total += ((b - a) % 1440) / 60
                    fl = []
                    if not valid:
                        fl.append("invalid_timing_token")
                    if not is_nil and not tokens:
                        fl.append("unparsed_timing")
                    if not re.fullmatch(r"\d+", code):
                        fl.append("ambiguous_feeder_code_scientific_notation"
                                  if re.fullmatch(r"\d+(\.\d+)?E\+?\d+", code, re.I)
                                  else "non_numeric_feeder_code")
                    if not is_nil and cat.upper() == "I":
                        fl.append("category_I_with_timing_review")
                    rows.append({
                        "utility": "LESCO", "page": pi, "s_no": s_no,
                        "sub_division": subdiv, "grid_station": grid,
                        "feeder_name": feeder, "feeder_code": code,
                        "category": cat, "timing_raw": timing,
                        "category_is_nil": is_nil,
                        "window_count": len(tokens),
                        "computed_hours": round(total, 2) if tokens else 0,
                        "flags": _flags(*fl), **prov,
                    })
    return rows


def collect_lesco(refresh):
    r, _ = get_raw("lesco_current_lmp.pdf", LESCO_PDF, refresh=refresh)
    prov = _prov("lesco_current_lmp.pdf", LESCO_PDF)
    rows = parse_lesco_pdf(r.content, prov)
    # Separate maintenance shutdown schedule: saved raw for audit, NOT merged here.
    try:
        get_raw("lesco_shutdown_18-20_dec_2026.pdf", LESCO_SHUTDOWN, refresh=refresh)
    except Exception as e:  # keep load-management collection usable if this optional file moves
        print("WARNING: LESCO shutdown schedule not saved:", e)
    print(f"LESCO: {len(rows)} feeders")
    return rows


# --------------------------------------------------------------------------- PESCO
def _suspect_grid(name):
    for tok in name.split():
        if re.search(r"[A-Za-z]\d|\d[A-Za-z]", tok) and not re.fullmatch(r"(?i)\d+(kv|v|mva)", tok):
            return True
        switches = sum(1 for a, b in zip(tok, tok[1:])
                       if (a.islower() and b.isupper()) or (a.isupper() and b.islower()))
        if switches >= 3:
            return True
    return False


def parse_pesco_pdf(content, prov):
    rows = []
    with pdfplumber.open(io.BytesIO(content)) as pdf:
        header = None
        for pi, p in enumerate(pdf.pages, 1):
            tables = p.extract_tables()
            if not tables:
                continue
            for tab in tables:
                for raw in tab:
                    c = [None if x is None else " ".join(x.split()) for x in raw]
                    if not c:
                        continue
                    if any(str(x).upper().replace(" ", "") in ("S.NO.", "S.NO") for x in c if x):
                        header = c
                        continue
                    if not c[0] or not re.fullmatch(r"\d+", c[0]):
                        continue
                    c += [""] * (28 - len(c))
                    s_no, grid, feeder, stated = c[0], c[1], c[2], c[3]
                    slots = c[4:28]
                    valid = all(x in ("P", "O") for x in slots)
                    o_count = sum(1 for x in slots if x == "O")
                    fl = []
                    if not valid:
                        fl.append("invalid_hourly_cell")
                    try:
                        stated_val = float(stated)
                    except Exception:
                        stated_val = None
                        fl.append("non_numeric_stated_hours")
                    if stated_val is not None and abs(stated_val - o_count) > 1e-9:
                        fl.append("stated_vs_O_count_mismatch")
                    if _suspect_grid(grid):
                        fl.append("suspect_grid_name_ocr")
                    rows.append({
                        "utility": "PESCO", "page": pi, "s_no": s_no,
                        "grid_name": grid, "feeder_name": feeder,
                        "stated_hours": stated, "computed_hours": o_count,
                        "hourly_slots": "|".join(slots),
                        "flags": _flags(*fl), **prov,
                    })
    return rows


def collect_pesco(refresh):
    r, _ = get_raw("pesco_lms.pdf", PESCO_PDF, refresh=refresh)
    prov = _prov("pesco_lms.pdf", PESCO_PDF)
    rows = parse_pesco_pdf(r.content, prov)
    print(f"PESCO: {len(rows)} feeders")
    return rows


# --------------------------------------------------------------------------- QESCO
Q_BANDS = [("name", 168, 262), ("amp", 262, 282), ("times", 282, 465),
           ("stated_hrs", 465, 494), ("atc_loss", 494, 525),
           ("as_per_atc", 525, 550), ("diff", 550, 573), ("consumers", 573, 700)]
Q_WIN = re.compile(r"^(\d{1,2})-(\d{1,2})$")


def parse_qesco_page(p, pi):
    words = p.extract_words(x_tolerance=1.5, y_tolerance=2, keep_blank_chars=False)
    ws = [w for w in words if w["x0"] >= 133 and w["top"] >= 78]
    ws.sort(key=lambda w: (w["top"], w["x0"]))
    lines = []
    for w in ws:
        if lines and abs(w["top"] - lines[-1]["y"]) <= 2.5:
            lines[-1]["ws"].append(w)
            lines[-1]["y"] = sum(x["top"] for x in lines[-1]["ws"]) / len(lines[-1]["ws"])
        else:
            lines.append({"y": w["top"], "ws": [w]})
    starts = []
    for ln in lines:
        if not any(168 <= w["x0"] < 262 for w in ln["ws"]):
            continue
        has_data = any((262 <= w["x0"] < 291) or (291 <= w["x0"] < 465) for w in ln["ws"])
        has_fullcode = any(133 <= w["x0"] < 168 and
                           (re.fullmatch(r"\d{4,6}", w["text"]) or w["text"] == "New"
                            or re.fullmatch(r"\*+", w["text"])) for w in ln["ws"])
        if has_data or has_fullcode or not starts:
            starts.append(ln["y"])
    out = []
    for i, sy in enumerate(starts):
        y0 = sy - 4.0
        y1 = (starts[i + 1] - 1.5) if i + 1 < len(starts) else sy + 16
        seg = [w for w in ws if y0 <= w["top"] < y1]
        row = {"page": pi, "y": round(sy, 1)}
        cws = sorted([w for w in seg if 133 <= w["x0"] < 168],
                     key=lambda w: (w["top"], w["x0"]))
        ctoks = [w["text"] for w in cws
                 if re.fullmatch(r"\d{1,6}|\*+|New", w["text"])]
        if ctoks and all(re.fullmatch(r"\d+", t) for t in ctoks):
            code = "".join(ctoks)
        elif ctoks:
            code = ctoks[0] if len(ctoks) == 1 else " ".join(ctoks)
        else:
            code = ""
        row["code"] = code
        for nm, lo, hi in Q_BANDS:
            sw = sorted([w for w in seg if lo <= w["x0"] < hi],
                        key=lambda w: (round(w["top"] / 3), w["x0"]))
            row[nm] = " ".join(w["text"] for w in sw)
        out.append(row)
    return out


def collect_qesco(refresh):
    r, _ = get_raw("qesco_shutdown_06082026.pdf", QESCO_PDF, refresh=refresh)
    prov = _prov("qesco_shutdown_06082026.pdf", QESCO_PDF)
    parsed = []
    with pdfplumber.open(io.BytesIO(r.content)) as pdf:
        for pi, p in enumerate(pdf.pages, 1):
            parsed += parse_qesco_page(p, pi)
    rows = []
    for x in parsed:
        toks = x["times"].split()
        timed = bool(toks) and all(Q_WIN.match(t) for t in toks)
        kind = "timed" if timed else ("blank" if not toks else "status")
        total = 0.0
        valid = True
        if timed:
            for t in toks:
                a, b = map(int, Q_WIN.match(t).groups())
                if a > 23 or b > 24:
                    valid = False
                total += ((b - a) % 24)
        fl = []
        if kind == "timed":
            try:
                st = float(x["stated_hrs"])
            except Exception:
                st = None
            if not valid:
                fl.append("invalid_window")
            if st is None or abs(total - st) > 1e-9:
                fl.append("window_sum_vs_stated_mismatch")
            status = "scheduled_times"
        elif kind == "status":
            status = x["times"]
            fl.append("status_in_time_column")
            try:
                if float(x["stated_hrs"]) != 0:
                    fl.append("non_zero_stated_hours_on_status_row")
            except Exception:
                if x["stated_hrs"]:
                    fl.append("non_numeric_stated_hours_on_status_row")
        else:
            status = "blank_times"
            fl.append("blank_times")
            try:
                if float(x["stated_hrs"]) != 0:
                    fl.append("non_zero_stated_hours_on_blank_row")
            except Exception:
                if x["stated_hrs"]:
                    fl.append("non_numeric_stated_hours_on_blank_row")
        if "-0" in (x["stated_hrs"].split() if x["stated_hrs"] else []):
            fl.append("negative_zero_source")
        if not x["code"]:
            fl.append("blank_feeder_code_not_inherited")
        elif not re.fullmatch(r"\d+", x["code"]):
            fl.append("non_numeric_feeder_code")
        if x["diff"] == "X":
            fl.append("diff_X_source")
        if x["diff"].startswith("-"):
            fl.append("negative_diff_source")
        rows.append({
            "utility": "QESCO", "page": x["page"], "y": x["y"],
            "feeder_code": x["code"], "feeder_name": x["name"],
            "amp": x["amp"], "times_raw": x["times"], "row_type": kind,
            "status_or_kind": status,
            "stated_hours": x["stated_hrs"],
            "computed_hours": total if timed else "",
            "window_count": len(toks) if timed else 0,
            "atc_loss": x["atc_loss"], "as_per_atc": x["as_per_atc"],
            "diff": x["diff"], "consumers": x["consumers"],
            "flags": _flags(*fl), **prov,
        })
    print(f"QESCO: {len(rows)} rows", dict(Counter(r["row_type"] for r in rows)))
    return rows


# --------------------------------------------------------------------------- combined/summary
def build_combined(iesco, lesco, pesco, qesco):
    comb = []

    def add(utility, grain, region, code, name, status, stated, computed,
            windows, raw, flags, prov):
        comb.append({"utility": utility, "record_grain": grain, "region": region,
                     "feeder_code": code, "feeder_name": name,
                     "category_or_status": status, "stated_hours": stated,
                     "computed_hours": computed, "window_count": windows,
                     "schedule_raw": raw, "flags": flags,
                     "source_file": prov.get("source_file", ""),
                     "source_url": prov.get("source_url", ""),
                     "source_sha256": prov.get("source_sha256", ""),
                     "collected_at": prov.get("collected_at", "")})

    for r in iesco:
        add("IESCO", "iesco_feeder_tier", r["region"], r["feeder_code"], r["feeder_name"],
            r["tier_label"], r["tier_hours_expected"], r["computed_hours"],
            r["window_count"], r["schedule_raw"], r["flags"], r)
    for r in lesco:
        add("LESCO", "lesco_feeder", r["sub_division"], r["feeder_code"], r["feeder_name"],
            r["category"], "", r["computed_hours"], r["window_count"],
            r["timing_raw"], r["flags"], r)
    for r in pesco:
        add("PESCO", "pesco_feeder", r["grid_name"], "", r["feeder_name"],
            "", r["stated_hours"], r["computed_hours"], r["computed_hours"],
            r["hourly_slots"], r["flags"], r)
    for r in qesco:
        add("QESCO", "qesco_feeder", "", r["feeder_code"], r["feeder_name"],
            r["status_or_kind"], r["stated_hours"], r["computed_hours"],
            r["window_count"], r["times_raw"], r["flags"], r)
    # legacy KE file (feeder_and_grid summary, no feeder code); kept as its own grain
    ke_path = OUT / "ke_loadshed.csv"
    if ke_path.exists():
        with ke_path.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                add("K-Electric", "ke_feeder_cycle", "", "", r.get("feeder_and_grid", ""),
                    "scheduled", "", r.get("scheduled_hours_per_day", ""),
                    r.get("cycles", ""), "", "legacy_ke_summary_no_feeder_code",
                    {"source_file": "", "source_url": r.get("source_url", ""),
                     "source_sha256": "", "collected_at": ""})
    return comb


def build_summary(comb):
    groups = defaultdict(list)
    for r in comb:
        groups[(r["utility"], r["record_grain"])].append(r)
    out = []
    for (util, grain), rs in sorted(groups.items()):
        hrs = []
        for r in rs:
            if r["computed_hours"] != "":
                try:
                    hrs.append(float(r["computed_hours"]))
                except Exception:
                    pass
        codes = {r["feeder_code"] for r in rs if r["feeder_code"]}
        regions = sorted({r["region"] for r in rs if r["region"]})
        flagged = sum(1 for r in rs if r["flags"])
        status_rows = sum(1 for r in rs if r["utility"] == "QESCO" and r["category_or_status"] not in
                          ("scheduled_times", "blank_times"))
        blank_rows = sum(1 for r in rs if r["utility"] == "QESCO" and r["category_or_status"] == "blank_times")
        out.append({
            "utility": util, "record_grain": grain, "rows": len(rs),
            "distinct_feeder_codes": len(codes),
            "region_or_group_count": len(regions),
            "sample_regions": " | ".join(regions[:5]),
            "status_rows": status_rows, "blank_time_rows": blank_rows,
            "flagged_rows": flagged,
            "min_hours": min(hrs) if hrs else "",
            "median_hours": sorted(hrs)[len(hrs) // 2] if hrs else "",
            "max_hours": max(hrs) if hrs else "",
            "source_files": " | ".join(sorted({r["source_file"] for r in rs if r["source_file"]})),
            "notes": ("QESCO rows include status/blank rows; see flags" if util == "QESCO" else ""),
        })
    return out


def main(refresh=False):
    iesco = collect_iesco(refresh)
    time.sleep(1)
    lesco = collect_lesco(refresh)
    time.sleep(1)
    pesco = collect_pesco(refresh)
    time.sleep(1)
    qesco = collect_qesco(refresh)
    write_csv("iesco_loadshed.csv", iesco)
    write_csv("lesco_loadshed.csv", lesco)
    write_csv("pesco_loadshed.csv", pesco)
    write_csv("qesco_loadshed.csv", qesco)
    comb = build_combined(iesco, lesco, pesco, qesco)
    write_csv("loadshedding_combined.csv", comb)
    write_csv("loadshedding_summary.csv", build_summary(comb))
    # concise console checks
    for name, rows in [("IESCO", iesco), ("LESCO", lesco), ("PESCO", pesco), ("QESCO", qesco)]:
        fl = Counter(f for r in rows for f in r["flags"].split(";") if f)
        print(f"{name}: flags {dict(fl)}")


if __name__ == "__main__":
    main("--refresh" in sys.argv)
