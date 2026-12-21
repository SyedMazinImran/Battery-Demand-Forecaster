"""FBR customs duty rates and concessions relevant to batteries.

Two official sources are collected for FY 2025-26 and FY 2026-27:

1. Pakistan Customs Tariff (First Schedule to the Customs Act, 1969)
   - page 244 contains headings 85.06 (primary cells/batteries) and
     85.07 (electric accumulators, including lithium-ion and lead-acid).
   - we parse the printed rows from the PDF layout instead of typing rates.

2. Fifth Schedule to the Customs Act, 1969 (concessions / exemptions)
   - only battery/lithium-relevant rows are extracted.
   - the Fifth Schedule is a multi-column legal table, so the rows below are
     a curated list. Every row is checked against the text of the cited PDF
     page(s) before it is written; if the source text does not contain the
     expected fragment the collector stops with an error instead of guessing.

Important limits (see README):
- The First Schedule shows customs duty (CD) only. Additional customs duty,
  regulatory duty, sales tax and withholding tax are separate instruments.
- A concession is conditional and may not apply to a particular importer.
  It is policy context, not proof that a shipment paid that rate.
"""
import re
from pathlib import Path

import pdfplumber

from .common import RAW, get_raw, manifest_info, sha256_bytes, write_csv

TARIFF_PAGE = 244  # printed page number in both Pakistan Customs Tariff PDFs

SOURCES = {
    "2025-26": {
        "tariff": {
            "raw": "fbr_tariff_2025-26.pdf",
            "url": "https://download1.fbr.gov.pk/Docs/20258111683941732Tariff-2025-26.pdf",
            "doc": "20258111683941732Tariff-2025-26.pdf",
        },
        "fifth": {
            "raw": "fbr_fifth_schedule_2025-26.pdf",
            "url": "https://download1.fbr.gov.pk/Docs/202585238495687Fifth-Schedule.pdf",
            "doc": "202585238495687Fifth-Schedule.pdf",
        },
    },
    "2026-27": {
        "tariff": {
            "raw": "fbr_tariff_2026-27.pdf",
            "url": "https://download1.fbr.gov.pk/Docs/20268251181330180Tariff-2026-27.pdf",
            "doc": "20268251181330180Tariff-2026-27.pdf",
        },
        "fifth": {
            "raw": "fbr_fifth_schedule_2026-27.pdf",
            "url": "https://download1.fbr.gov.pk/Docs/2026825118858478FifthSchedule2026-27.pdf",
            "doc": "2026825118858478FifthSchedule2026-27.pdf",
        },
    },
}

# Rates we expect to read from First Schedule page 244. Used as a guard against
# a shifted page or changed layout when the collector is re-run in future.
EXPECTED_FIRST_SCHEDULE = {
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


def norm(text):
    """Lower-case and collapse whitespace so PDF line breaks do not matter."""
    return re.sub(r"\s+", " ", text or "").lower()


def source_meta(kind, fy):
    cfg = SOURCES[fy][kind]
    r, path = get_raw(cfg["raw"], cfg["url"])
    info = manifest_info(cfg["raw"])
    sha = sha256_bytes(Path(path).read_bytes())
    if info.get("sha256") and info["sha256"] != sha:
        raise RuntimeError(f"manifest hash mismatch for {cfg['raw']}")
    return {
        "path": Path(path),
        "sha": sha,
        "collected_at": info.get("collected_at", ""),
        "doc": cfg["doc"],
        "url": cfg["url"],
        "raw": cfg["raw"],
    }


def parse_first_schedule(pdf_path, fy):
    """Read 8506/8507 rows from the First Schedule page using layout text."""
    with pdfplumber.open(pdf_path) as pdf:
        if len(pdf.pages) < TARIFF_PAGE:
            raise RuntimeError(f"{pdf_path.name}: fewer than {TARIFF_PAGE} pages")
        page = pdf.pages[TARIFF_PAGE - 1]
        text = page.extract_text(layout=True) or ""

    rows, current = [], None
    in_scope = False
    for line in text.splitlines():
        stripped = line.strip()
        if re.match(r"^85\.06\b", stripped):
            in_scope = True
            current = None
            continue
        if re.match(r"^85\.08\b", stripped):
            break
        if not in_scope:
            continue
        m = re.match(r"^\s*(850[67]\.\d{4})\s+(.*?)\s+(\d+(?:\.\d+)?)\s*$", line)
        if m:
            code, desc, rate = m.group(1), m.group(2).strip(), float(m.group(3))
            desc = re.sub(r"^[-\s]+", "", desc)
            current = {
                "fiscal_year": fy,
                "hs_heading": code[:4][:2] + "." + code[2:4],
                "pct_code": code,
                "description": desc,
                "customs_duty_pct": rate,
                "page_number": TARIFF_PAGE,
            }
            rows.append(current)
            continue
        # Continuation lines of a multi-line description (e.g. 8507.1010/1020).
        # Section headings start with '-' or are empty and are skipped.
        if (current and stripped and not stripped.startswith("-")
                and not re.match(r"^85\.", stripped)
                and not re.fullmatch(r"\d{1,3}", stripped)):
            current["description"] = (current["description"] + " " + stripped).strip()

    got = {r["pct_code"]: r["customs_duty_pct"] for r in rows}
    expected = EXPECTED_FIRST_SCHEDULE[fy]
    if got != expected:
        missing = {k: v for k, v in expected.items() if got.get(k) != v}
        extra = {k: v for k, v in got.items() if k not in expected}
        raise RuntimeError(f"First Schedule {fy} mismatch: {missing} extra={extra}")
    return rows


# Fifth Schedule rows. Each tuple:
# (part, item_ref, product_description, pct_codes, rate_text, condition_text,
#  cited_page, {page: [must-contain fragments]}, note)
FIFTH_ROWS = {
    "2025-26": [
        ("Part-I", "20(1)(i)",
         "Batteries for specific utilization with the system (not exceeding 50 Ah in case of portable system), as part of an off-grid/on-grid solar power system",
         "8507.2090; 8507.3000; 8507.6000", "0%",
         "Imported as part of off-grid/on-grid solar power system under item 20(1); item 20 rate is 0% (Nil)",
         23, {22: ["following items for use with solar energy: - nil 0%"],
              23: ["batteries for specific utilization with the", "8507.2090", "8507.3000", "8507.6000"]}, ""),
        ("Part-I", "21(3)(b)(ii)",
         "Deep Cycle Solar Storage batteries (parts for solar desalination system)",
         "8507.2000", "0%", "Dedicated use with solar desalination system (item 21(3)(b))",
         23, {23: ["deep cycle solar storage batteries", "8507.2000 0%"]}, ""),
        ("Part-I", "21(5)(d)",
         "Parts of Lithium Batteries (cells, copper bar, BMS, casing, harness, terminals, cables, accessories; see page sub-list)",
         "8507.9000; 7407.1010; other codes in sub-list (see source)", "0%",
         "If imported by the local assemblers or manufacturers of Lithium Batteries registered under the Sales Tax Act, 1990, subject to quota determination by the Input Output Co-efficient Organization (IOCO)",
         24, {24: ["(d) parts of lithium batteries 0%", "if imported by the", "lithium batteries", "organization (ioco)"]}, ""),
        ("Part-I", "21(6)(d)",
         "Lithium ion batteries manufacturing machinery and equipment (26 listed machines)",
         "multiple machinery codes (see source; not a battery product code)", "0%",
         "Imported by manufacturing units of Solar Cells, Solar Panels, Solar Inverters & Solar Batteries; EDB certification per Annex-B; goods not to be sold/disposed of without prior FBR approval and payment of duties/taxes; condition (iv) of preamble",
         26, {25: ["6. following machinery and equipment 0%", "inverters & solar", "batteries:-"],
              26: ["(d) lithium ion batteries manufacturing machinery and equipment."]}, ""),
        ("Part-I", "21(8)(vi)",
         "Deep Cycle Cell/ Battery (for use with wind turbine)",
         "8507.2000", "0%", "Dedicated use with wind turbine (item 21(8))",
         27, {27: ["deep cycle cell/ battery (for use with", "8507.2000 0%", "wind turbine)."]}, ""),
        ("Part-I", "22(viii)",
         "PV module, with or without related components including inverters, charge controllers and solar batteries",
         "8541.4300; 8504.4090; 8507.0000 (heading-level code as printed)", "0%",
         "Item 22: items for promotion of renewable energy technologies or conservation of energy",
         27, {27: ["pv module, with or without, the related", "solar batteries.", "8507.0000", "0%"]},
         "PCT code printed as 8507.0000 (4-digit heading, not an 8-digit national code); recorded as printed"),
        ("Part-III", "143",
         "Lithium Ion Cells",
         "8507.6000", "0%",
         "If imported by manufacturers registered under the Sales Tax Act 1990, of lithium-ion batteries subject to quota determination by IOCO",
         73, {73: ["143 lithium ion cells 8507.6000 0%", "quota determination by ioco."]}, ""),
        ("Part-III", "110",
         "Lithium iron phosphate battery (Li-Fe-PO4)",
         "8506.5000", "8%", "Nil (no condition printed)",
         69, {69: ["110 lithium iron phosphate 8506.5000 8% nil"]},
         "As printed, this concession shows 8% while the FY2025-26 First Schedule lists 8506.5000 at 0%; flagged for review, not corrected"),
        ("Part-V(A) Table-II", "S.No.1(i)(a)",
         "Electric auto rickshaw (PCT 8703.8030) - CKD EV specific components: Batteries other than lead acid",
         "85.07 (heading, as printed)", "1% (notwithstanding First Schedule rate)",
         "Admissible to manufacturers of electric auto rickshaws for a period of five years from 1 July 2020, subject to certification and quota determination by EDB",
         76, {76: ["electric auto", "rickshaw (pct code", "8703.8030)", "batteries other than lead", "acid (pct code 85.07),", "1st july, 2020"]}, ""),
        ("Part-V(A) Table-II", "S.No.2(i)(a)",
         "3-Wheeler electric loader (PCT 8711.6060) - CKD EV specific components: Batteries other than lead acid",
         "85.07 (heading, as printed)", "1% (notwithstanding First Schedule rate)",
         "Admissible to manufacturers of 3-Wheeler electric loader for a period of five years from 1 July 2020, subject to certification and quota determination by EDB",
         77, {77: ["3-wheeler electric", "loader (pct code", "8711.6060)", "batteries other than lead", "acid (pct code 85.07)", "from 1st july, 2020"]}, ""),
        ("Part-V(A) Table-II", "S.No.3(i)(g)",
         "Electric motorcycle (PCT 8711.6040) - CKD EV specific components: Batteries other than lead acid",
         "85.07 (heading, as printed)", "1% (notwithstanding First Schedule rate)",
         "Admissible to manufacturers of electric motorcycle for a period of five years from 1 July 2020, subject to certification and quota determination by EDB",
         78, {78: ["electric motorcycle", "8711.6040)", "batteries other than lead", "acid(pct code 85.07)", "july, 2020"]}, ""),
        ("Part-V(B) Table-II", "S.No.1",
         "Parts for Hybrid Electric Vehicle (HEV): battery pack and its parts (plus cooling system, battery voltage sensor, inverter assembly, motor/generator, charging system, control unit, junction box)",
         "Respective headings", "4%",
         "Admissible to manufacturers of Hybrid electric vehicles subject to certification and quota determination by EDB",
         81, {81: ["following parts for hybrid", "electric vehicle", "battery pack and its", "4%", "subject to certification and"]}, ""),
        ("Part-V(B) Table-II", "S.No.2",
         "Parts for Plug-in Hybrid Electric Vehicle (PHEV): battery pack and its parts (plus cooling system, battery voltage sensor, inverter assembly, motor/generator, charging system, control unit, junction box, charger, charging port)",
         "Respective headings", "3%",
         "Admissible to manufacturers of Plug-in Hybrid electric vehicles subject to certification and quota determination by EDB",
         82, {82: ["following parts for plug-in-", "hybrid electric vehicle", "battery pack and its", "3%"]}, ""),
    ],
    "2026-27": [
        ("Part-I", "20(1)(i)",
         "Batteries for specific utilization with the system (not exceeding 50 Ah in case of portable system), as part of an off-grid/on-grid solar power system",
         "8507.2090; 8507.3000; 8507.6000", "0%",
         "Imported as part of off-grid/on-grid solar power system under item 20(1); item 20 rate is 0% (Nil)",
         11, {11: ["20 following items for use with solar energy: - nil 0%",
                   "batteries for specific utilization with the system",
                   "8507.2090", "8507.3000", "8507.6000"]}, ""),
        ("Part-I", "21(3)(b)(ii)",
         "Deep Cycle Solar Storage batteries (parts for solar desalination system)",
         "8507.2000", "0%", "Dedicated use with solar desalination system (item 21(3)(b))",
         12, {12: ["deep cycle solar storage batteries", "8507.2000 0%"]}, ""),
        ("Part-I", "21(5)(d)",
         "Parts of Lithium Batteries (cells, BMS, casing, harness set, terminals, power cables, fan, breaker, screws, covers, accessories; see page sub-list)",
         "8507.9000; other codes in sub-list (see source)", "0%",
         "If imported by the local assemblers or manufacturers of Lithium Batteries registered under the Sales Tax Act, 1990, subject to quota determination by the Input Output Co-efficient Organization (IOCO)",
         13, {13: ["(d) parts of lithium batteries 0%", "if imported by the local assemblers or", "manufacturers of lithium batteries", "organization (ioco)."]}, ""),
        ("Part-I", "21(6)(d)",
         "Lithium ion batteries manufacturing machinery and equipment (list includes many 'Omitted' entries in FY2026-27; storage tanks, glue port, transfer tanks, booster pumps, magnetic filters shown)",
         "multiple machinery codes (see source; not a battery product code)", "0%",
         "Imported by manufacturing units of Solar Cells, Solar Panels, Solar Inverters & Solar Batteries; EDB certification per Annex-B; goods not to be sold/disposed of without prior FBR approval and payment of duties/taxes; condition (iv) of preamble",
         14, {13: ["6. following machinery and equipment imported", "0%"],
              14: ["(d) lithium ion batteries manufacturing machinery and equipment."]}, ""),
        ("Part-I", "21(8)(vi)",
         "Deep Cycle Cell/ Battery (for use with wind turbine)",
         "8507.2000", "0%", "Dedicated use with wind turbine (item 21(8))",
         15, {15: ["deep cycle cell/ battery (for use with", "8507.2000 0%", "wind turbine)."]}, ""),
        ("Part-I", "22(viii)",
         "PV module, with or without related components including inverters, charge controllers and solar batteries",
         "8504.4090; 8507.0000 (heading-level code as printed); solar cell code shown as [Omitted]", "0%",
         "Item 22: items for promotion of renewable energy technologies or conservation of energy",
         15, {15: ["pv module, with or without, the related", "solar batteries.", "8507.0000", "[omitted ] 0%"]},
         "PCT code printed as 8507.0000 (4-digit heading, not an 8-digit national code); recorded as printed"),
        ("Part-III", "143",
         "Lithium Ion Cells",
         "8507.6000", "0%",
         "If imported by manufacturers registered under the Sales Tax Act 1990, of lithium-ion batteries subject to quota determination by IOCO",
         48, {48: ["143 lithium ion cells 8507.6000 0%", "quota determination by ioco."]}, ""),
        ("Part-V(A) Table-II", "S.No.1(i)(a)",
         "Electric auto rickshaw (PCT 8703.8030) - CKD EV specific components: Batteries other than lead acid",
         "85.07 (heading, as printed)", "1% (notwithstanding First Schedule rate)",
         "Admissible to manufacturers of electric auto rickshaws on and from 1 July 2025 till 30 June 2027, subject to certification and quota determination by EDB",
         51, {51: ["1. electric auto rickshaw (pct", "8703.8030)", "batteries other than lead acid (pct", "code 85.07)", "on and from the 1st day", "of july, 2025 till 30th"]}, ""),
        ("Part-V(A) Table-II", "S.No.2(i)(a)",
         "3-Wheeler electric loader (PCT 8711.6060) - CKD EV specific components: Batteries other than lead acid",
         "85.07 (heading, as printed)", "1% (notwithstanding First Schedule rate)",
         "Admissible to manufacturers of 3-Wheeler electric loader on and from 1 July 2025 till 30 June 2027, subject to certification and quota determination by EDB",
         51, {51: ["2. 3-wheeler electric loader", "(pct code 8711.6060)", "batteries other than lead acid (pct", "code 85.07),", "on and from the 1st day", "of july, 2025 till 30th", "day of june, 2027"]}, ""),
        ("Part-V(A) Table-II", "S.No.3(i)(g)",
         "Electric motorcycle (PCT 8711.6040) - CKD EV specific components: Batteries other than lead acid",
         "85.07 (heading, as printed)", "1% (notwithstanding First Schedule rate)",
         "Admissible to manufacturers of electric motorcycle on and from 1 July 2025 till 30 June 2027, subject to certification and quota determination by EDB",
         52, {52: ["3. electric motorcycle (pct", "code 8711.6040)", "batteries other than lead acid(pct", "code 85.07)", "on and from the 1st day", "july, 2025 till 30th day", "of june, 2027"]}, ""),
        ("Part-V(A) Table-III", "S.No.2",
         "Import of inputs for manufacturing of EV specific parts (S.No.1, 2 and 3 of Table-II), by vendors and OEMs of EV manufacturing",
         "EV specific parts inputs (see Table-II; includes batteries other than lead acid)", "0%",
         "Admissible to manufacturers and vendors of EV specific parts, subject to certification and quota determination by EDB; conditions under SRO 655(I)/2006 dated 22.06.2006",
         54, {54: ["2. import of inputs for manufacturing of ev", "specific parts, as mentioned against s. no.", "1, 2 and 3, of table-ii above, by vendors", "0%"]}, ""),
        ("Part-V(B) Table-II", "S.No.1",
         "Parts for Hybrid Electric Vehicle (HEV): battery pack and its parts (plus cooling system, battery voltage sensor, inverter assembly, motor/generator, charging system, control unit, junction box)",
         "Respective headings", "4%",
         "Admissible to manufacturers of Hybrid electric vehicles subject to certification and quota determination by EDB",
         54, {54: ["following parts for hybrid electric", "battery pack and its parts:", "4%"],
              55: ["cooling system for battery packs", "battery charging system / inlet"]}, ""),
        ("Part-V(B) Table-II", "S.No.2",
         "Parts for Plug-in Hybrid Electric Vehicle (PHEV): battery pack and its parts (plus cooling system, battery voltage sensor, inverter assembly, motor/generator, charging system, control unit, junction box, charger, charging port)",
         "Respective headings", "3%",
         "Admissible to manufacturers of Plug-in Hybrid electric vehicles subject to certification and quota determination by EDB",
         55, {55: ["2. following parts for plug-in-hybrid", "electric vehicle: -", "battery pack and its parts:", "3%"]}, ""),
    ],
}


def parse_fifth_schedule(pdf_path, fy, meta):
    with pdfplumber.open(pdf_path) as pdf:
        pages = [norm(p.extract_text() or "") for p in pdf.pages]
        if fy == "2026-27" and any("8506.5000" in p for p in pages):
            raise RuntimeError("Unexpected 8506.5000 in FY2026-27 Fifth Schedule; review curated rows")
        if fy == "2025-26" and not any("8506.5000" in p for p in pages):
            raise RuntimeError("Expected 8506.5000 row in FY2025-26 Fifth Schedule not found")

        out = []
        for (part, item_ref, product, codes, rate, condition, cited_page,
             checks, note) in FIFTH_ROWS[fy]:
            for page_no, fragments in checks.items():
                text = pages[page_no - 1]
                for frag in fragments:
                    if norm(frag) not in text:
                        raise RuntimeError(
                            f"Fifth Schedule {fy} p{page_no} missing fragment {frag!r} "
                            f"for {part} {item_ref}")
            out.append({
                "fiscal_year": fy,
                "part": part,
                "item_ref": item_ref,
                "product_description": product,
                "pct_codes": codes,
                "customs_duty_pct": rate,
                "condition_text": condition,
                "page_number": cited_page,
                "source_document": meta["doc"],
                "source_url": meta["url"],
                "raw_file": meta["raw"],
                "raw_sha256": meta["sha"],
                "collected_at": meta["collected_at"],
                "verification_status": "verified_against_official_pdf_page_text",
                "note": note,
            })
    return out


def main():
    duty_rows, concession_rows = [], []
    for fy in ("2025-26", "2026-27"):
        tmeta = source_meta("tariff", fy)
        fmeta = source_meta("fifth", fy)
        parsed = parse_first_schedule(tmeta["path"], fy)
        for r in parsed:
            r.update({
                "source_document": tmeta["doc"],
                "source_url": tmeta["url"],
                "raw_file": tmeta["raw"],
                "raw_sha256": tmeta["sha"],
                "collected_at": tmeta["collected_at"],
                "note": "First Schedule customs duty (CD) only; ACD, regulatory duty, sales tax and withholding tax are separate",
            })
            duty_rows.append(r)
        concession_rows.extend(parse_fifth_schedule(fmeta["path"], fy, fmeta))

    duty_cols = ["fiscal_year", "hs_heading", "pct_code", "description",
                 "customs_duty_pct", "page_number", "source_document",
                 "source_url", "raw_file", "raw_sha256", "collected_at", "note"]
    concession_cols = ["fiscal_year", "part", "item_ref", "product_description",
                       "pct_codes", "customs_duty_pct", "condition_text",
                       "page_number", "source_document", "source_url",
                       "raw_file", "raw_sha256", "collected_at",
                       "verification_status", "note"]
    write_csv("fbr_battery_import_duties.csv", duty_rows, fieldnames=duty_cols)
    write_csv("fbr_battery_concessions.csv", concession_rows, fieldnames=concession_cols)


if __name__ == "__main__":
    main()
