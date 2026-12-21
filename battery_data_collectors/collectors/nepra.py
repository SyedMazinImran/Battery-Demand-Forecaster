"""NEPRA fuel-charge adjustments (FCA) and forward-looking FCA (FFCA).

What this collects
------------------
1. XWDISCO monthly FCA decisions (2024 onward), from NEPRA's tariff index.
   The dedicated "Distribution XWDISCOs.php" page is currently an empty shell, while
   "Distribution LESCO.php" exposes the same XWDISCO decision list (380 rows at the
   time of writing). We therefore index from the LESCO page.
2. K-Electric (KE) monthly FCA decisions (2024 - March 2025) from the KE tariff index.
   From July 2025 onward the XWDISCO notifications explicitly extend the uniform FCA
   to KE consumers; those rows live in nepra_fca.csv with applies_to_ke=True.
3. The FFCA decision and SRO 2353(I)/2026 for Oct-Dec 2026 consumption, billed
   Dec 2026 - Feb 2027.

Why the parsing is careful
--------------------------
The PDFs are scanned with an OCR text layer. Every final notification triplet
(actual - reference = FCA) is arithmetic-checked to +/- 0.0015. The CPPA-G claimed
triplet is parsed from the earlier decision narrative and kept separately. When OCR
loses a digit, the collector records the repair instead of silently trusting it.

Important interpretation rules
------------------------------
- fca_rs_per_kwh is the *notified* rate, not the utility's request.
- For KE, the decision body may show a different "worked out" rate because NEPRA
  provisionally retained part of a negative FCA. The notification rate is the billed
  rate; worked_out_fca_rs_per_kwh keeps the decision-body figure separately.
- XWDISCO FCAs apply to KE only where the notification says so (from July 2025).
- October 2026 monthly XWDISCO FCA is determined but not separately charged: the
  FFCA of Rs 2.86/kWh replaces it during the FFCA control period.
"""
import io
import re
from datetime import datetime

import pdfplumber
from bs4 import BeautifulSoup

from .common import Downloaded, get_raw, manifest_info, write_csv

XW_INDEX = "https://nepra.org.pk/tariff/Distribution%20LESCO.php"
KE_INDEX = "https://nepra.org.pk/tariff/Distribution%20K-Electric.php"
SINCE_YEAR = 2024

MONTHS = ("January|February|March|April|May|June|July|August|"
          "September|October|November|December")
MONTH_NUM = {m.lower(): i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July",
     "August", "September", "October", "November", "December"], 1)}


# ---------------------------------------------------------------------------
# small text/number helpers
# ---------------------------------------------------------------------------
def clean_num(s, map_s=False):
    """Turn an OCR number into a float, keeping at most four decimal places.

    OCR commonly splits numbers across spaces ("7.3 149"), uses l/I for 1, O for 0,
    and sometimes S for 8. Trailing OCR noise (for example "7.86961kWh") is ignored
    once four decimal digits have been read.
    """
    if s is None:
        return None
    s = s.replace("l", "1").replace("I", "1").replace("O", "0")
    if map_s:
        s = s.replace("S", "8")
    s = s.replace(",", "")
    s = re.sub(r"\s+", "", s)
    m = re.match(r"^(\d+)\.(\d+)", s)
    if not m:
        return None
    try:
        return float(f"{m.group(1)}.{m.group(2)[:4]}")
    except ValueError:
        return None


def amounts(seg, map_s=False):
    """Extract Rs amounts from a text segment, preserving their order."""
    out = []
    # Rs, Rs., Rs,, R5 (OCR) and similar forms. The captured text stops before
    # letters such as the k in kWh, so no unit suffix is required.
    for m in re.finditer(r"(?:Rs|R\.?s|R5|Its)[.,]?\s*\(?\s*([0-9lIOS][0-9lIOS\s.,]{1,18})",
                         seg):
        v = clean_num(m.group(1), map_s=map_s)
        if v is not None:
            out.append(v)
    if not out:
        for m in re.finditer(r"(\d{1,2}[.,]\s*\d[\d\s]{2,6})", seg):
            v = clean_num(m.group(1), map_s=map_s)
            if v is not None:
                out.append(v)
    return out


def flat(text):
    return " ".join((text or "").split())


def iso_date(ddmmyyyy):
    return datetime.strptime(ddmmyyyy, "%d-%m-%Y").strftime("%Y-%m-%d")


def month_label_to_iso(label):
    """'October 2026' -> '2026-10'."""
    if not label:
        return ""
    m = re.search(r"([A-Za-z]+)\s+(\d{4})", label)
    if not m:
        return ""
    n = MONTH_NUM.get(m.group(1).lower())
    return f"{m.group(2)}-{n:02d}" if n else ""


def short_month_label(mon_abbr, yy_or_yyyy=None):
    """'Oct-2026' or 'Dec-26' -> (month_name, year, iso 'YYYY-MM')."""
    m = re.match(r"([A-Za-z]{3})[a-z]*[-\s]?(\d{2,4})", mon_abbr.strip())
    if not m:
        return None
    abbr = m.group(1).title()
    # first three letters identify every month uniquely
    for name in MONTH_NUM:
        if name[:3] == abbr.lower():
            year = int(m.group(2))
            if year < 100:
                year += 2000
            return name.title(), year, f"{year}-{MONTH_NUM[name]:02d}"
    return None


def read_pdf(content):
    """Return a list of flattened page texts."""
    with pdfplumber.open(io.BytesIO(content)) as pdf:
        return [flat(p.extract_text() or "") for p in pdf.pages]


def raw_meta(name):
    info = manifest_info(name)
    return {"raw_file": name, "raw_sha256": info.get("sha256", ""),
            "collected_at": info.get("collected_at", "")}


# ---------------------------------------------------------------------------
# NEPRA tariff index
# ---------------------------------------------------------------------------
def list_decisions(index_url, raw_name, label):
    r, _ = get_raw(raw_name, index_url, refresh=True, timeout=120)
    soup = BeautifulSoup(r.content, "lxml")
    rows = {}
    for tr in soup.find_all("tr"):
        cells = tr.find_all("td", recursive=False)
        link = tr.find("a", href=True)
        if len(cells) < 3 or not link:
            continue
        date = cells[0].get_text(strip=True)
        title = flat(cells[1].get_text(" ", strip=True))
        if not re.fullmatch(r"\d\d-\d\d-\d{4}", date):
            continue
        if int(date[-4:]) < SINCE_YEAR:
            continue
        url = link["href"]
        if url.startswith("/"):
            url = "https://nepra.org.pk" + url
        elif not url.lower().startswith("http"):
            url = index_url.rsplit("/", 1)[0] + "/" + url
        rows[url] = {"index_group": label, "decision_date_source": date,
                     "decision_date": iso_date(date), "title": title, "url": url}
    return list(rows.values())


def parse_consumption_months_from_title(title):
    """Extract consumption month(s) from an XWDISCO/KE decision title."""
    t = re.sub(r"\bf\s+or\b", "for", title, flags=re.I)
    # two months: "for the months of May 2024 and June 2024"
    m = re.search(r"months?\s+of\s+([A-Za-z]+)\s+(20\d{2})\s+and\s+([A-Za-z]+)\s+(20\d{2})",
                  t, re.I)
    if m:
        return [(f"{m.group(1).title()} {m.group(2)}", f"{m.group(2)}-{MONTH_NUM[m.group(1).lower()]:02d}"),
                (f"{m.group(3).title()} {m.group(4)}", f"{m.group(4)}-{MONTH_NUM[m.group(3).lower()]:02d}")]
    # range: "from July 2023 to March 2024"
    m = re.search(r"from\s+([A-Za-z]+)\s+(20\d{2})\s+to\s+([A-Za-z]+)\s+(20\d{2})",
                  t, re.I)
    if m:
        start = int(m.group(2)) * 12 + MONTH_NUM[m.group(1).lower()]
        end = int(m.group(4)) * 12 + MONTH_NUM[m.group(3).lower()]
        out = []
        for k in range(start, end + 1):
            y, mo = divmod(k - 1, 12)
            mo += 1
            out.append((f"{list(MONTH_NUM)[mo - 1].title()} {y}", f"{y}-{mo:02d}"))
        return out
    # single month: "month of April 2024" or "for November 2024"
    m = re.search(r"(?:month\s+of\s+|for\s+)([A-Za-z]+)\s+(20\d{2})", t, re.I)
    if m and m.group(1).lower() in MONTH_NUM:
        return [(f"{m.group(1).title()} {m.group(2)}",
                 f"{m.group(2)}-{MONTH_NUM[m.group(1).lower()]:02d}")]
    return []


# ---------------------------------------------------------------------------
# XWDISCO monthly FCA parsing
# ---------------------------------------------------------------------------
def parse_final_notification(page):
    """Parse the notification triplet on a final notification page.

    Returns a dict with raw candidate values and, when the arithmetic check passes,
    valid=True plus actual/reference/fca. Sign is taken from actual - reference;
    OCR sometimes drops the word Increase/Decrease or puts the amount before the
    label.
    """
    for ma in re.finditer(r"\bActual\b", page, re.I):
        mr = re.search(r"(?:Corresponding\s+Reference|Reference\s+Fuel|Corresponding_Reference)",
                       page[ma.end():], re.I)
        if not mr:
            continue
        ref_start = ma.end() + mr.start()
        ref_end = ma.end() + mr.end()
        seg_a = page[ma.end():ref_start]
        madj = re.search(
            r"(?:Fuel\s+Charges?\s+Adjustment|Fuel\s+Price\s+Variation|"
            r"National\s+Avg\.?\s+Uniform\s+(?:FCA|Fuel\s+Price\s+Variation)|"
            r"Uniform\s+FCA)\b", page[ref_end:], re.I)
        adj_start = ref_end + madj.start() if madj else ref_end + 120
        seg_r = page[ref_end:adj_start]
        tail = page[adj_start:adj_start + 300]
        A = amounts(seg_a, map_s=True)
        # A few notifications print the actual value immediately before "Actual".
        if not A:
            A = amounts(page[max(0, ma.start() - 100):ma.start()], map_s=True)
        R = amounts(seg_r, map_s=True)
        F = amounts(tail, map_s=True)
        # If the adjustment amount is printed before the label (e.g. March 2025),
        # it sits after the reference amount inside seg_r.
        candidates = (R[1:] if len(R) > 1 else []) + F
        res = {"A": A, "R": R, "candidates": candidates, "valid": False,
               "seg_a": seg_a[:140], "seg_r": seg_r[:160], "tail": tail[:180]}
        for a in A[:2]:
            for r in R[:1]:
                for f in candidates:
                    diff = round(a - r, 4)
                    if abs(abs(diff) - f) <= 0.0015:
                        res.update(valid=True, actual=a, reference=r,
                                   fca=round(f if diff >= 0 else -f, 4))
                        return res
        return res
    return None


def repair_actual_from_body(pages, final_page_no, reference, fca_mag):
    """When OCR loses the final-page actual, find a matching actual in the body."""
    for pno in range(final_page_no - 1, 0, -1):
        t = pages[pno - 1]
        for ma in re.finditer(r"\bActual\b", t, re.I):
            for a in amounts(t[ma.end():ma.end() + 180], map_s=True):
                if abs(abs(a - reference) - fca_mag) <= 0.0015:
                    return a, pno
    return None, None


def parse_claimed(pages):
    """Parse CPPA-G's claimed triplet from the early decision narrative.

    The narrative is preferred over OCR tables because table labels can be swapped.
    Sign is derived from actual - reference after checking the stated magnitude.
    """
    for pno, t in enumerate(pages[:4], 1):
        m = re.search(
            r"actual (?:pool )?(?:average )?(?:fuel charges? component|fuel cost|fcc)"
            r"[^.]{0,180}?claimed by CPPA[^.]{0,80}?is Rs[.,]?\s*"
            r"([0-9lIOS][0-9lIOS\s.,]{1,16})", t, re.I)
        if not m:
            continue
        actual = clean_num(m.group(1), map_s=True)
        if actual is None:
            continue
        tail = t[m.end():m.end() + 560]
        mr = re.search(
            r"(?:against|as against|vs\.?) (?:the )?reference[^.]{0,160}?Rs[.,]?\s*"
            r"([0-9lIOS][0-9lIOS\s.,]{1,16})", tail, re.I)
        if not mr:
            mr = re.search(
                r"reference (?:fuel charges? component|fuel cost component|fcc)"
                r"[^.]{0,160}?Rs[.,]?\s*([0-9lIOS][0-9lIOS\s.,]{1,16})", tail, re.I)
        if not mr:
            continue
        ref = clean_num(mr.group(1), map_s=True)
        if ref is None:
            continue
        tail2 = tail[mr.end():mr.end() + 320]
        mf = re.search(
            r"(increased|decreased|reduced|negative|positive)[^.]{0,100}?Rs[.,]?\s*"
            r"\(?\s*([0-9lIOS][0-9lIOS\s.,]{1,16})", tail2, re.I)
        mags = []
        if mf:
            mags.append(clean_num(mf.group(2), map_s=True))
        # Fallback for OCR wording such as "works out and claimed as Rs. 1.7267".
        mags.extend(amounts(tail2, map_s=True))
        diff = round(actual - ref, 4)
        for mag in mags:
            if mag is not None and abs(abs(diff) - mag) <= 0.0015:
                return {"actual": actual, "reference": ref, "fca": diff,
                        "page": pno}
    return None


def extract_billed(pages, final_page_no):
    """Extract 'billing month of <Month> <Year>' from the final notification.

    Normalises a few OCR slips (pound sign for 2 in a year, 'ot' for 'of', 0 for O
    in month names) without touching ordinary words.
    """
    pat = re.compile(r"billing\s+mon\w*\s+(?:of|ot|0f)\s+(" + MONTHS + r")\s+(\d{4})",
                     re.I)

    def normalise(t):
        t = t.replace("\u00a3", "2").replace("\uffe1", "2")
        t = re.sub(r"\b0ctober\b", "October", t, flags=re.I)
        t = re.sub(r"\bN0vember\b", "November", t, flags=re.I)
        t = re.sub(r"\bDecernber\b", "December", t, flags=re.I)
        return t

    ordered = [pages[final_page_no - 1]] + list(reversed(pages[:final_page_no - 1]))
    for t in ordered:
        m = pat.search(normalise(t))
        if m:
            label = f"{m.group(1).title()} {m.group(2)}"
            return label, month_label_to_iso(label)
    return "", ""


def parse_xw_decision(pdf_bytes):
    pages = read_pdf(pdf_bytes)
    final_page_no = None
    parsed = None
    for pno in range(len(pages), 0, -1):
        if re.search(r"\bNOTIFICATION\b", pages[pno - 1], re.I):
            candidate = parse_final_notification(pages[pno - 1])
            if candidate:
                final_page_no, parsed = pno, candidate
                break
    if not parsed:
        return {"status": "REVIEW", "verification_status": "no notification page parsed",
                "pages": len(pages)}
    repaired = ""
    if not parsed.get("valid"):
        ref = parsed["R"][0] if parsed.get("R") else None
        mags = parsed.get("candidates") or []
        if ref is not None and mags:
            a, pno = repair_actual_from_body(pages, final_page_no, ref, mags[0])
            if a is not None:
                diff = round(a - ref, 4)
                parsed.update(valid=True, actual=a, reference=ref,
                              fca=round(mags[0] if diff >= 0 else -mags[0], 4))
                repaired = f"actual repaired from body page {pno}"
    final_text = pages[final_page_no - 1]
    billed_in, billed_iso = extract_billed(pages, final_page_no)
    claimed = parse_claimed(pages)
    # From July 2025 NEPRA extends the uniform XWDISCO FCA to KE. OCR sometimes
    # renders KE as KB or ICE ("consumers of KB", "ICE and XWDISCOs").
    applies_to_ke = bool(
        re.search(r"K[\-\.\s]?Electric|\bKE\b|\bKB\b|\bICE\b", final_text)
        or re.search(r"consumers?\s+of\s+(?:KE|KB|ICE|K[\-\.\s]?Electric)", final_text, re.I)
        or re.search(r"categories?\s+of\s+(?:KE|KB|ICE)\s+and\s+XWDISCOs", final_text, re.I))
    separately_charged = not bool(re.search(
        r"(?:shall|will)\s+not\s+be\s+separately\s+charged|not separately charged",
        final_text, re.I))
    if parsed.get("valid"):
        note = ""
        if not separately_charged:
            note = ("Monthly FCA determined but not separately charged during the FFCA "
                    "control period; FFCA Rs 2.86/kWh applies to Oct-Dec 2026 consumption "
                    "billed Dec 2026-Feb 2027 (SRO 2353(I)/2026).")
        status = "parsed_repaired" if repaired else "parsed"
        verification = "arithmetic_verified" + ("; " + repaired if repaired else "")
        return {"status": status, "verification_status": verification,
                "actual": parsed["actual"], "reference": parsed["reference"],
                "fca_rs_per_kwh": parsed["fca"], "billed_in": billed_in,
                "billed_in_iso": billed_iso, "applies_to_ke": applies_to_ke,
                "separately_charged": separately_charged, "note": note,
                "claimed_actual": claimed["actual"] if claimed else "",
                "claimed_reference": claimed["reference"] if claimed else "",
                "claimed_fca": claimed["fca"] if claimed else "",
                "claimed_page": claimed["page"] if claimed else "",
                "final_page": final_page_no, "pages": len(pages)}
    return {"status": "REVIEW", "verification_status": "final notification arithmetic check failed",
            "actual": "", "reference": "", "fca_rs_per_kwh": "", "billed_in": billed_in,
            "billed_in_iso": billed_iso, "applies_to_ke": applies_to_ke,
            "separately_charged": separately_charged, "note": "",
            "claimed_actual": claimed["actual"] if claimed else "",
            "claimed_reference": claimed["reference"] if claimed else "",
            "claimed_fca": claimed["fca"] if claimed else "",
            "claimed_page": claimed["page"] if claimed else "",
            "final_page": final_page_no, "pages": len(pages),
            "raw_debug": {"A": parsed.get("A"), "R": parsed.get("R"),
                          "candidates": parsed.get("candidates")}}


# ---------------------------------------------------------------------------
# K-Electric FCA parsing
# ---------------------------------------------------------------------------
# SRO numbers and notification dates read from the cover letters/notifications.
# Sep-2024's notification OCR does not expose a reliable SRO number, so it is left blank.
KE_SRO = {
    ("multi", "2024-06-06"): ("811(I)/2024", "2024-06-06",
        "Corrigendum dated 07-06-2024 corrected the subject SRO from a typo to 811(I)/2024."),
    ("2024-04", "2024-07-05"): ("978(I)/2024", "2024-07-05", ""),
    ("2024-05", "2024-08-21"): ("1277(I)/2024", "2024-08-21",
        "Cover letter OCR shows I277; read as 1277(I)/2024."),
    ("2024-06", "2024-08-21"): ("1277(I)/2024", "2024-08-21",
        "Cover letter OCR shows I277; read as 1277(I)/2024."),
    ("2024-07", "2024-10-25"): ("1652(I)/2024", "2024-10-25", ""),
    ("2024-08", "2024-11-04"): ("1737(I)/2024", "2024-11-04", ""),
    ("2024-09", "2024-12-02"): ("", "2024-12-02",
        "SRO number obscured in the scanned notification."),
    ("2024-10", "2025-01-07"): ("06(I)/2025", "2025-01-07", ""),
    ("2024-11", "2025-02-12"): ("146(I)/2025", "2025-02-12", ""),
    ("2024-12", "2025-03-06"): ("259(I)/2025", "2025-03-06", ""),
    ("2025-01", "2025-04-03"): ("487(I)/2025", "2025-03-28",
        "Corrected notification letter dated 03-04-2025: original letter had SRO 460(I)/2025 "
        "inadvertently; corrected SRO is 487(I)/2025 dated 28.03.2025."),
    ("2025-02", "2025-05-09"): ("767(I)/2025", "2025-05-09", ""),
    ("2025-03", "2025-06-05"): ("1045(I)/2025", "2025-06-05", ""),
}


def ke_raw_name(decision_date, url):
    base = url.rsplit("/", 1)[-1]
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", base)
    name = f"nepra_ke_{decision_date}_{base}"[:140]
    if not name.lower().endswith(".pdf"):
        name += ".pdf"
    return name


def find_notification_page(pages):
    """Last page whose text has the notification heading.

    The heading is upper-case 'NOTIFICATION'; a case-insensitive search can
    accidentally match prose such as 'before the notification of this decision'
    on an appended member note.
    """
    for pno in range(len(pages), 0, -1):
        if re.search(r"\bNOTIFICATION\b", pages[pno - 1]):
            return pno
    for pno in range(len(pages), 0, -1):
        if re.search(r"\bNOTIFICATION\b", pages[pno - 1], re.I):
            return pno
    return None


def parse_ke_notification(pages, consumption_label, consumption_iso):
    """Parse a single-month KE notification row and billing month."""
    final_no = find_notification_page(pages)
    if final_no is None:
        return None
    t = pages[final_no - 1]
    # Example notification rows:
    #   March 2025 (2.9898) June 2025
    #   August 2024 0.4013 January 2025
    #   February 2025 (3 .6396) May 2025
    pat = re.compile(
        re.escape(consumption_label) + r"\s*(\(?)\s*([0-9][0-9\s.]{2,10})\s*(\)?)\s*"
        r"(" + MONTHS + r")\s+(\d{4})", re.I)
    m = pat.search(t)
    if not m:
        return None
    mag = clean_num(m.group(2))
    if mag is None:
        return None
    negative = bool(m.group(1) or m.group(3)) or bool(re.search(
        r"negative\s+FCA\s+for\s+the\s+month\s+of\s+" + re.escape(consumption_label),
        t, re.I))
    rate = round(-mag if negative else mag, 4)
    billed = f"{m.group(4).title()} {m.group(5)}"
    return {"final_page": final_no, "pages": len(pages), "fca_rs_per_kwh": rate,
            "billed_in": billed, "billed_in_iso": month_label_to_iso(billed),
            "raw_match": m.group(0)}


def parse_ke_worked_out(pages):
    """Find an explicitly stated worked-out FCA and a provisional retention note."""
    worked = ""
    note = ""
    for pno, t in enumerate(pages, 1):
        m = re.search(
            r"worked[- ]out\s+(?:a\s+)?(?:negative|positive)?\s*FCA\s+of\s+Rs\.?\s*"
            r"([0-9lIOS][0-9lIOS\s.,]{1,12}?)\s*[/f]?\s*k", t, re.I)
        if not m:
            m = re.search(
                r"worked out as\s+(?:a\s+)?(?:negative|positive)?\s*Rs\.?\s*"
                r"([0-9lIOS][0-9lIOS\s.,]{1,12}?)\s*[/f]?\s*k", t, re.I)
        if m:
            val = clean_num(m.group(1), map_s=True)
            if val is not None:
                worked = round(-val if re.search(r"negative", m.group(0), re.I) else val, 4)
        # Keep a source sentence about provisional retention/withholding.
        if not note:
            mn = re.search(
                r"(?:provisionally\s+(?:retained|withheld|withhold)|allow retention of|"
                r"decided to (?:withhold|withheld|retained?))[^.]{0,220}\.", t, re.I)
            if mn:
                note = mn.group(0).strip()
    return worked, note


def parse_ke_combined_two_month(pages, consumption_months):
    """Parse a two-month KE notification (May + June 2024) where each month has
    its own rate and billing month, e.g.:
        May 2024 2.5934 October 2024
        June 2024 3.1688 November 2024
    """
    final_no = find_notification_page(pages)
    if final_no is None:
        return {}
    t = pages[final_no - 1]
    out = {}
    for label, iso in consumption_months:
        m = re.search(
            re.escape(label) + r"\s*(\(?)\s*([0-9][0-9\s.]{1,10}?)\s*(\)?)\s*"
            r"(" + MONTHS + r")\s+(\d{4})", t, re.I)
        if not m:
            continue
        mag = clean_num(m.group(2))
        if mag is None:
            continue
        negative = bool(m.group(1) or m.group(3)) or bool(re.search(
            r"negative\s+FCA\s+for\s+the\s+month\s+of\s+" + re.escape(label), t, re.I))
        billed = f"{m.group(4).title()} {m.group(5)}"
        out[iso] = {"fca_rs_per_kwh": round(-mag if negative else mag, 4),
                    "billed_in": billed, "billed_in_iso": month_label_to_iso(billed),
                    "raw_match": m.group(0), "final_page": final_no}
    return out


def parse_ke_multi_month(pages):
    """Parse the Jul-2023 to Mar-2024 nine-month FCA row and four-month recovery table.

    Returns (fca_page, fca_values, recovery_rows). The recovery table lives in the
    decision body (OCR'd "Recover)'") and its arithmetic is checked row by row.
    """
    fca_page, vals = None, None
    for pno, t in enumerate(pages, 1):
        m = re.search(r"\bFCA\s+((?:\(?\d\.\d{4}\)?\s*){9})", t)
        if not m:
            continue
        row = []
        for x in m.group(1).split():
            neg = x.startswith("(")
            v = clean_num(x.strip("()"))
            if v is None:
                row = []
                break
            row.append(-v if neg else v)
        if len(row) == 9:
            fca_page, vals = pno, row
            break

    recovery = []
    for pno, t in enumerate(pages, 1):
        mrec = re.search(r"\bRecover\w*\b", t)
        if not mrec or "Jun-24" not in t:
            continue
        seg = t[mrec.start():]
        cut = re.search(r"\b21\.\s*In the light|In the light of above", seg)
        if cut:
            seg = seg[:cut.start()]
        pat = re.compile(
            r"\b(Jun|Jul|Aug|Sep)[.\s-]*24\b(.*?)(?=\b(?:Jun|Jul|Aug|Sep)[.\s-]*24\b|$)",
            re.I)
        for rm in pat.finditer(seg):
            chunk = rm.group(2)
            if "=" not in chunk:
                continue
            lhs, rhs = chunk.split("=", 1)
            # OCR joins "3. 1057" and renders '+' as "-i-"; normalise both.
            lhs = re.sub(r"(\d)\.\s+(\d{4})", r"\1.\2", lhs)
            lhs = lhs.replace("-i-", "+").replace("-i", "+").replace("\u2014", "-")
            parts = []
            for nm in re.finditer(r"([+\-]?)\s*\(?(\d\.\d{4})\)?", lhs):
                sign = -1.0 if nm.group(1) == "-" else 1.0
                parts.append(sign * float(nm.group(2)))
            rate_m = re.search(r"(\d)\.\s*(\d{4})", rhs)
            if not parts or not rate_m:
                continue
            rate = round(float(f"{rate_m.group(1)}.{rate_m.group(2)}"), 4)
            comp_months = []
            for cm in re.finditer(
                    r"(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[.\s-]*(\d{2})\b",
                    lhs):
                ab = cm.group(1).title()
                yy = int(cm.group(2)) + 2000
                full = next((n.title() for n in MONTH_NUM if n[:3] == ab[:3].lower()), ab)
                comp_months.append((f"{full} {yy}", f"{yy}-{MONTH_NUM[full.lower()]:02d}"))
            mon_abbr = rm.group(1).title()
            full_rec = next((n.title() for n in MONTH_NUM if n[:3] == mon_abbr[:3].lower()), mon_abbr)
            calc = ""
            for val in parts:
                if not calc:
                    calc = f"{val:.4f}" if val >= 0 else f"-{abs(val):.4f}"
                else:
                    calc += (" + " if val >= 0 else " - ") + f"{abs(val):.4f}"
            calc += f" = {rate:.4f}"
            recovery.append({
                "recovery_label": f"{full_rec} 2024",
                "recovery_iso": f"2024-{MONTH_NUM[full_rec.lower()]:02d}",
                "rate": rate,
                "components": parts,
                "component_months": comp_months,
                "calculation": calc,
                "arithmetic_ok": abs(round(sum(parts), 4) - rate) <= 0.0002,
                "page": pno,
            })
        if recovery:
            break
    return fca_page, vals, recovery


def parse_ke_decision(pdf_bytes, decision_date_iso, consumption_months, raw_name):
    """Parse one canonical KE decision.

    consumption_months is a list of (label, iso) tuples.
    """
    pages = read_pdf(pdf_bytes)
    if len(consumption_months) == 1:
        key_single = consumption_months[0][1]
        notif = parse_ke_notification(pages, consumption_months[0][0],
                                      consumption_months[0][1])
        if not notif:
            return [{"consumption_month": consumption_months[0][0],
                     "consumption_month_iso": consumption_months[0][1],
                     "decision_date": decision_date_iso,
                     "status": "REVIEW",
                     "verification_status": "notification row not parsed",
                     **raw_meta(raw_name)}]
        worked, provisional_note = parse_ke_worked_out(pages)
        sro, notif_date, sro_note = KE_SRO.get(
            (key_single, decision_date_iso), ("", decision_date_iso, ""))
        note_bits = []
        if worked != "" and abs(worked - notif["fca_rs_per_kwh"]) > 0.0001:
            note_bits.append(
                f"Decision body worked out Rs {worked}/kWh; notification/billed FCA is "
                f"Rs {notif['fca_rs_per_kwh']}/kWh because NEPRA provisionally retained part "
                "of the negative FCA.")
        if sro_note:
            note_bits.append(sro_note)
        if provisional_note:
            note_bits.append("Provisional note: " + provisional_note)
        return [{
            "consumption_month": consumption_months[0][0],
            "consumption_month_iso": consumption_months[0][1],
            "decision_date": decision_date_iso,
            "notification_date": notif_date,
            "billed_in": notif["billed_in"],
            "billed_in_iso": notif["billed_in_iso"],
            "fca_rs_per_kwh": notif["fca_rs_per_kwh"],
            "worked_out_fca_rs_per_kwh": worked,
            "notification_basis": "notification SRO value",
            "provisional": "yes",
            "scope": "K-Electric (KE) service area only",
            "decision_type": "single_month",
            "status": "parsed",
            "verification_status": "notification table parsed; notification value is the billed rate",
            "note": " ".join(note_bits),
            "provisional_adjustment_note": provisional_note,
            "sro": sro,
            "raw_match": notif["raw_match"],
            "final_page": notif["final_page"],
            **raw_meta(raw_name)}]
    if len(consumption_months) == 2:
        # Combined two-month decision (May + June 2024): two separate rates.
        parsed = parse_ke_combined_two_month(pages, consumption_months)
        out = []
        for label, iso in consumption_months:
            sro, notif_date, sro_note = KE_SRO.get(
                (iso, decision_date_iso), ("", decision_date_iso, ""))
            info = parsed.get(iso)
            if not info:
                out.append({
                    "consumption_month": label, "consumption_month_iso": iso,
                    "decision_date": decision_date_iso, "billed_in": "",
                    "billed_in_iso": "", "fca_rs_per_kwh": "",
                    "worked_out_fca_rs_per_kwh": "", "provisional": "yes",
                    "scope": "K-Electric (KE) service area only",
                    "decision_type": "combined_two_month", "status": "REVIEW",
                    "verification_status": "notification row not parsed",
                    "note": sro_note, "sro": sro, **raw_meta(raw_name)})
                continue
            out.append({
                "consumption_month": label,
                "consumption_month_iso": iso,
                "decision_date": decision_date_iso,
                "notification_date": notif_date,
                "billed_in": info["billed_in"],
                "billed_in_iso": info["billed_in_iso"],
                "fca_rs_per_kwh": info["fca_rs_per_kwh"],
                "worked_out_fca_rs_per_kwh": "",
                "notification_basis": "notification SRO value",
                "provisional": "yes",
                "scope": "K-Electric (KE) service area only",
                "decision_type": "combined_two_month",
                "status": "parsed",
                "verification_status": "notification table parsed; notification value is the billed rate",
                "note": ("Combined two-month decision; each month has its own notification rate "
                         "and billing month. " + sro_note).strip(),
                "provisional_adjustment_note": "",
                "sro": sro,
                "raw_match": info["raw_match"],
                "final_page": info["final_page"],
                **raw_meta(raw_name)})
        return out
    # staggered multi-month (Jul-2023 to Mar-2024)
    fca_page, vals, recovery = parse_ke_multi_month(pages)
    sro, notif_date, sro_note = KE_SRO.get(("multi", decision_date_iso),
                                           ("", decision_date_iso, ""))
    out = []
    if fca_page is None or len(recovery) != 4 or not all(r["arithmetic_ok"] for r in recovery):
        for label, iso in consumption_months:
            out.append({"consumption_month": label, "consumption_month_iso": iso,
                        "decision_date": decision_date_iso, "billed_in": "",
                        "billed_in_iso": "", "fca_rs_per_kwh": "",
                        "worked_out_fca_rs_per_kwh": "", "provisional": "yes",
                        "scope": "K-Electric (KE) service area only",
                        "decision_type": "multi_month_staggered",
                        "status": "REVIEW",
                        "verification_status": "multi-month table or recovery schedule not parsed",
                        "note": sro_note, "sro": sro, **raw_meta(raw_name)})
        return out, recovery, pages
    for (label, iso), val in zip(consumption_months, vals):
        out.append({
            "consumption_month": label,
            "consumption_month_iso": iso,
            "decision_date": decision_date_iso,
            "notification_date": notif_date,
            "billed_in": "Jun-Sep 2024 (staggered recovery; see nepra_fca_ke_recovery.csv)",
            "billed_in_iso": "",
            "fca_rs_per_kwh": "",
            "worked_out_fca_rs_per_kwh": val,
            "notification_basis": "staggered recovery schedule; monthly decision table value shown as worked_out_fca_rs_per_kwh",
            "provisional": "yes",
            "scope": "K-Electric (KE) service area only",
            "decision_type": "multi_month_staggered",
            "status": "staggered_recovery",
            "verification_status": "decision table parsed; recovery schedule arithmetic verified",
            "note": "Nine-month decision (Jul 2023-Mar 2024) recovered over Jun-Sep 2024 in four combined rates. " + sro_note,
            "provisional_adjustment_note": "",
            "sro": sro,
            "raw_match": f"decision table p{fca_page}",
            "final_page": fca_page,
            **raw_meta(raw_name)})
    return out, recovery, pages


# ---------------------------------------------------------------------------
# FFCA parsing
# ---------------------------------------------------------------------------
def parse_ffca(decision_bytes, sro_bytes, oct_notification_bytes):
    dec_pages = read_pdf(decision_bytes)
    sro_pages = read_pdf(sro_bytes)
    oct_pages = read_pdf(oct_notification_bytes)
    dec_text = " ".join(dec_pages)
    oct_text = oct_pages[-1] if oct_pages else ""
    # Order paragraph (OCR): "FFCA of Rs.2.86fkWh is hereby approved for the period of
    # Oct-2026 to Dec- 2026, to be charged in Dec-26 to Feb-27 respectively."
    m = re.search(
        r"FFCA\s+of\s+Rs\.?\s*([0-9]+(?:\.[0-9]+)?)\s*[/f]?\s*kWh\s+is\s+hereby\s+approved"
        r"\s+for\s+the\s+period\s+of\s+([A-Za-z]{3,9})\s*-\s*(\d{4})\s+to\s+"
        r"([A-Za-z]{3,9})\s*-\s*(\d{4}),?\s+to\s+be\s+charged\s+in\s+"
        r"([A-Za-z]{3,9})\s*-\s*(\d{2,4})\s+to\s+([A-Za-z]{3,9})\s*-\s*(\d{2,4})"
        r"\s+respectively", dec_text, re.I)
    if not m:
        return [], {"status": "REVIEW", "verification_status": "FFCA order paragraph not parsed"}
    rate = float(m.group(1))
    start = short_month_label(f"{m.group(2)}-{m.group(3)}")
    end = short_month_label(f"{m.group(4)}-{m.group(5)}")
    bill_start = short_month_label(f"{m.group(6)}-{m.group(7)}")
    bill_end = short_month_label(f"{m.group(8)}-{m.group(9)}")
    if not all([start, end, bill_start, bill_end]):
        return [], {"status": "REVIEW", "verification_status": "FFCA period month parsing failed"}
    # Build the three consumption months.
    sm = start[1] * 12 + MONTH_NUM[start[0].lower()]
    em = end[1] * 12 + MONTH_NUM[end[0].lower()]
    bsm = bill_start[1] * 12 + MONTH_NUM[bill_start[0].lower()]
    consumption = []
    for k in range(sm, em + 1):
        y, mo = divmod(k - 1, 12)
        mo += 1
        consumption.append((list(MONTH_NUM)[mo - 1].title(), y, mo, k))
    if len(consumption) != 3 or bsm != sm + 2:
        return [], {"status": "REVIEW",
                    "verification_status": "FFCA period length or billing lag check failed"}
    # Applicability details from the October 2026 monthly FCA notification, which
    # implements the FFCA in the first billing month.
    exclusions = ""
    me = re.search(r"except\s+([^.]*?)\.", oct_text, re.I)
    if me:
        exclusions = flat(me.group(1))
    includes_incremental = bool(re.search(r"Incremental\s+Consumption\s+Package",
                                           oct_text, re.I))
    rows = []
    for i, (mon_name, year, mo, k) in enumerate(consumption):
        bmonth = bsm + i
        by, bmo = divmod(bmonth - 1, 12)
        bmo += 1
        bname = list(MONTH_NUM)[bmo - 1].title()
        rows.append({
            "consumption_month": f"{mon_name} {year}",
            "consumption_month_iso": f"{year}-{mo:02d}",
            "billed_in": f"{bname} {by}",
            "billed_in_iso": f"{by}-{bmo:02d}",
            "fca_rs_per_kwh": rate,
            "scope": "XWDISCOs and K-Electric (KE) consumers",
            "exclusions": exclusions,
            "includes_incremental_consumption_package": includes_incremental,
            "decision_date": "2026-12-08",
            "sro": "2353(I)/2026",
            "note": ("Rate and control period from FFCA decision dated 08-12-2026 and "
                     "SRO 2353(I)/2026; exclusions and incremental-package rule from the "
                     "October 2026 monthly FCA notification dated 08-12-2026. Monthly FCA "
                     "for Oct 2026 is determined but not separately charged."),
        })
    meta = {"status": "parsed", "verification_status":
            "FFCA order paragraph parsed; three consumption months and +2 billing lag verified",
            "rate": rate}
    return rows, meta


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    decisions_rows = []

    # --- XWDISCO monthly FCA -------------------------------------------------
    xw_index = list_decisions(XW_INDEX, "nepra_xwdisco_index.html", "XWDISCO")
    xw_monthly = {}
    ffca_decision = None
    ffca_sro = None
    for row in xw_index:
        title = row["title"]
        if re.search(r"Notification\s+S\.R\.O", title, re.I) and not re.search(r"\bDecision\b", title, re.I):
            # Still pick up the FFCA SRO row explicitly below.
            if re.search(r"2353\s*\(I\)/2026", title, re.I):
                ffca_sro = row
            continue
        if re.search(r"forward[- ]looking", title, re.I) or re.search(r"\bFFCA\b", title, re.I):
            if re.search(r"2353\s*\(I\)/2026", title, re.I):
                ffca_sro = row
            elif re.search(r"FORWARD[- ]LOOKING", title, re.I) or re.search(r"\bFFCA\b", title, re.I):
                ffca_decision = row
            continue
        months = parse_consumption_months_from_title(title)
        if len(months) != 1:
            continue
        # Exclude period/forward-looking items; only monthly FCA decisions.
        if re.search(r"forward|period of", title, re.I):
            continue
        key = months[0][1]
        prev = xw_monthly.get(key)
        # If two decisions exist for the same consumption month, keep the later one
        # (e.g. a corrected decision); record a warning in the decision row.
        if prev is None or row["decision_date"] > prev["decision_date"]:
            xw_monthly[key] = row
    xw_rows = sorted(xw_monthly.values(), key=lambda r: r["decision_date"])
    print(f"XWDISCO monthly FCA decisions selected: {len(xw_rows)}")

    fca_rows = []
    for row in xw_rows:
        months = parse_consumption_months_from_title(row["title"])
        label, iso = months[0]
        raw_name = f"nepra_fca_{label.replace(' ', '_')}_{row['decision_date_source']}.pdf"
        r, _ = get_raw(raw_name, row["url"], timeout=180)
        parsed = parse_xw_decision(r.content)
        rec = {
            "consumption_month": label,
            "consumption_month_iso": iso,
            "decision_date": row["decision_date"],
            "billed_in": parsed.get("billed_in", ""),
            "billed_in_iso": parsed.get("billed_in_iso", ""),
            "actual": parsed.get("actual", ""),
            "reference": parsed.get("reference", ""),
            "fca_rs_per_kwh": parsed.get("fca_rs_per_kwh", ""),
            "claimed_actual": parsed.get("claimed_actual", ""),
            "claimed_reference": parsed.get("claimed_reference", ""),
            "claimed_fca": parsed.get("claimed_fca", ""),
            "claimed_page": parsed.get("claimed_page", ""),
            "applies_to_ke": parsed.get("applies_to_ke", ""),
            "separately_charged": parsed.get("separately_charged", ""),
            "status": parsed.get("status", ""),
            "verification_status": parsed.get("verification_status", ""),
            "note": parsed.get("note", ""),
            "final_page": parsed.get("final_page", ""),
            "url": row["url"],
            "title": row["title"],
            **raw_meta(raw_name),
        }
        fca_rows.append(rec)
        decisions_rows.append({
            "group": "XWDISCO", "category": "monthly_fca",
            "decision_date": row["decision_date"],
            "consumption_months": label,
            "title": row["title"], "url": row["url"],
            "used_for_parse": "yes",
            "note": f"final page {rec['final_page']}; status {rec['status']}",
            **raw_meta(raw_name)})
        print(f"  {label:15} {rec['status']:15} FCA={rec['fca_rs_per_kwh']} "
              f"billed={rec['billed_in']} KE={rec['applies_to_ke']}")

    write_csv("nepra_fca.csv", fca_rows)

    # --- FFCA decision + SRO ------------------------------------------------
    ffca_rows = []
    ffca_meta = {"status": "REVIEW"}
    if ffca_decision and ffca_sro:
        dec_raw = "nepra_ffca_decision_08-12-2026.pdf"
        sro_raw = "nepra_ffca_sro_2353_08-12-2026.pdf"
        dec_r, _ = get_raw(dec_raw, ffca_decision["url"], timeout=180)
        sro_r, _ = get_raw(sro_raw, ffca_sro["url"], timeout=180)
        # October 2026 monthly notification supplies exclusions and the incremental rule.
        oct_raw = "nepra_fca_October_2026_08-12-2026.pdf"
        oct_bytes = None
        for f in fca_rows:
            if f["consumption_month"] == "October 2026":
                # raw file is in data/raw; get_raw will reuse the manifest copy.
                oct_r, _ = get_raw(oct_raw, f["url"], timeout=180)
                oct_bytes = oct_r.content
                break
        if oct_bytes:
            ffca_rows, ffca_meta = parse_ffca(dec_r.content, sro_r.content, oct_bytes)
        for row in ffca_rows:
            row.update({
                "decision_url": ffca_decision["url"],
                "sro_url": ffca_sro["url"],
                "raw_file": dec_raw,
                "raw_sha256": manifest_info(dec_raw).get("sha256", ""),
                "sro_raw_file": sro_raw,
                "sro_raw_sha256": manifest_info(sro_raw).get("sha256", ""),
                "collected_at": manifest_info(dec_raw).get("collected_at", ""),
            })
        write_csv("nepra_ffca.csv", ffca_rows)
        decisions_rows.append({
            "group": "XWDISCO", "category": "ffca_decision",
            "decision_date": ffca_decision["decision_date"],
            "consumption_months": "October 2026-December 2026",
            "title": ffca_decision["title"], "url": ffca_decision["url"],
            "used_for_parse": "yes",
            "note": f"FFCA parse status {ffca_meta.get('status')}",
            **raw_meta(dec_raw)})
        decisions_rows.append({
            "group": "XWDISCO", "category": "ffca_sro",
            "decision_date": ffca_sro["decision_date"],
            "consumption_months": "October 2026-December 2026",
            "title": ffca_sro["title"], "url": ffca_sro["url"],
            "used_for_parse": "yes",
            "note": "SRO 2353(I)/2026",
            **raw_meta(sro_raw)})
        print(f"FFCA rows: {len(ffca_rows)}; status {ffca_meta.get('status')} "
              f"rate {ffca_meta.get('rate')}")
    else:
        print("WARNING: FFCA decision/SRO not found in index")

    # --- K-Electric monthly FCA --------------------------------------------
    ke_index = list_decisions(KE_INDEX, "nepra_ke_index.html", "K-Electric")
    ke_candidates = []
    for row in ke_index:
        t = row["title"]
        if re.search(r"^Notification\s+S\.R\.O", t, re.I):
            continue
        if not re.search(r"FCA|Fuel\s+Charge", t, re.I):
            continue
        if not re.search(r"K-?Electric|\bKE\b", t + " " + row["url"], re.I):
            continue
        if "corrigendum" in t.lower():
            # Download for provenance but do not parse as another monthly decision.
            raw_name = ke_raw_name(row["decision_date_source"], row["url"])
            get_raw(raw_name, row["url"], timeout=180)
            decisions_rows.append({
                "group": "K-Electric", "category": "corrigendum",
                "decision_date": row["decision_date"],
                "consumption_months": "July 2023-March 2024",
                "title": t, "url": row["url"], "used_for_parse": "no",
                "note": "Corrects SRO reference in the 06-06-2024 decision; no new FCA values.",
                **raw_meta(raw_name)})
            continue
        months = parse_consumption_months_from_title(t)
        if not months:
            continue
        ke_candidates.append({**row, "consumption_months": months,
                              "raw_name": ke_raw_name(row["decision_date_source"], row["url"])})
    # Prefer the later corrected decision when two cover the same consumption month.
    canonical = {}
    for row in sorted(ke_candidates, key=lambda r: r["decision_date"]):
        for _, iso in row["consumption_months"]:
            canonical[iso] = row
    selected_ke = []
    seen = set()
    for row in sorted(ke_candidates, key=lambda r: r["decision_date"]):
        if all(canonical.get(iso) is row for _, iso in row["consumption_months"]):
            if row["url"] not in seen:
                selected_ke.append(row)
                seen.add(row["url"])
    print(f"KE monthly FCA decisions selected: {len(selected_ke)} "
          f"(from {len(ke_candidates)} candidates)")
    # Record superseded candidates (for example the original 28-03-2025 January 2025
    # letter, replaced by the corrected 03-04-2025 decision) without parsing them.
    selected_urls = {r["url"] for r in selected_ke}
    for row in sorted(ke_candidates, key=lambda r: r["decision_date"]):
        if row["url"] in selected_urls:
            continue
        get_raw(row["raw_name"], row["url"], timeout=180)
        later = sorted({canonical[iso]["decision_date"]
                        for _, iso in row["consumption_months"]})
        decisions_rows.append({
            "group": "K-Electric", "category": "monthly_fca_superseded",
            "decision_date": row["decision_date"],
            "consumption_months": ", ".join(m[0] for m in row["consumption_months"]),
            "title": row["title"], "url": row["url"], "used_for_parse": "no",
            "note": f"Superseded by later decision dated {', '.join(later)} "
                    "covering the same consumption month(s).",
            **raw_meta(row["raw_name"])})

    ke_rows = []
    recovery_rows = []
    for row in selected_ke:
        r, _ = get_raw(row["raw_name"], row["url"], timeout=180)
        res = parse_ke_decision(r.content, row["decision_date"],
                                row["consumption_months"], row["raw_name"])
        if isinstance(res, tuple):
            rows, recovery, pages = res
            for info in recovery:
                by, bm = map(int, info["recovery_iso"].split("-"))
                bname = list(MONTH_NUM)[bm - 1].title()
                comp_text = ""
                for clabel, _ in info["component_months"]:
                    comp_text = clabel if not comp_text else comp_text + " + " + clabel
                recovery_rows.append({
                    "recovery_month": f"{bname} {by}",
                    "recovery_month_iso": info["recovery_iso"],
                    "fca_rs_per_kwh": info["rate"],
                    "consumption_months": comp_text,
                    "calculation_note": info["calculation"],
                    "arithmetic_verified": info["arithmetic_ok"],
                    "decision_date": row["decision_date"],
                    "sro": KE_SRO.get(("multi", row["decision_date"]), ("",))[0],
                    "url": row["url"],
                    **raw_meta(row["raw_name"]),
                })
            decisions_rows.append({
                "group": "K-Electric", "category": "monthly_fca_multi_month",
                "decision_date": row["decision_date"],
                "consumption_months": "July 2023-March 2024",
                "title": row["title"], "url": row["url"],
                "used_for_parse": "yes",
                "note": f"{len(rows)} monthly rows + {len(recovery)} recovery rows",
                **raw_meta(row["raw_name"])})
        else:
            rows = res
            category = "monthly_fca_combined" if len(row["consumption_months"]) == 2 else "monthly_fca"
            decisions_rows.append({
                "group": "K-Electric", "category": category,
                "decision_date": row["decision_date"],
                "consumption_months": ", ".join(m[0] for m in row["consumption_months"]),
                "title": row["title"], "url": row["url"], "used_for_parse": "yes",
                "note": "parsed" + ("; combined two-month decision"
                                    if len(row["consumption_months"]) == 2 else ""),
                **raw_meta(row["raw_name"])})
        for rec in rows:
            rec.setdefault("url", row["url"])
            rec.setdefault("title", row["title"])
            ke_rows.append(rec)
            print(f"  KE {rec.get('consumption_month',''):15} "
                  f"{rec.get('status',''):18} billed={rec.get('billed_in','')} "
                  f"FCA={rec.get('fca_rs_per_kwh','')} worked={rec.get('worked_out_fca_rs_per_kwh','')}")
    # Keep a stable order: by consumption month ISO, then decision date.
    ke_rows.sort(key=lambda r: (r.get("consumption_month_iso", ""), r.get("decision_date", "")))
    write_csv("nepra_fca_ke.csv", ke_rows)
    recovery_rows.sort(key=lambda r: r["recovery_month_iso"])
    write_csv("nepra_fca_ke_recovery.csv", recovery_rows)

    # --- decisions index ----------------------------------------------------
    decisions_rows.sort(key=lambda r: (r["group"], r["decision_date"], r["category"], r["title"]))
    write_csv("nepra_decisions.csv", decisions_rows)
    print(f"Decisions index rows: {len(decisions_rows)}")


if __name__ == "__main__":
    main()
