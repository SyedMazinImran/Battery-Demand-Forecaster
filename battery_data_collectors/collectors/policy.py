"""Curated policy, tariff-adjustment and subsidy events from official documents.

This collector is deliberately conservative:

- Each document is downloaded once to data/raw with a URL/SHA-256 manifest row.
- Key facts are asserted against the text of the cited PDF page before rows are
  written. Nothing is filled in from memory or from news reports.
- Budget figures are budget allocations, not verified disbursements.
- A scanned PDF with no text layer is recorded with a clear verification status
  (manual reading of the rendered page) instead of pretending it was parsed.
- Two NEPRA PDFs have OCR text layers with errors. Facts taken from them are
  checked against short, readable fragments and marked accordingly.
"""
import re
from pathlib import Path

import pdfplumber

from .common import get_raw, manifest_info, sha256_bytes, write_csv

DOCS = {
    "ffca_decision": {
        "raw": "nepra_ffca_decision_08-12-2026.pdf",
        "url": "https://nepra.org.pk/tariff/Tariff/Ex-WAPDA%20DISCOS/2026/TRF-100%20XWDISCOS%20FFCA%20OCT-DEC%202026%2008-12-2026%2023084-101.PDF",
        "title": "NEPRA decision - Forward-looking Fuel Charges Adjustment (FFCA) Oct-Dec 2026",
    },
    "ffca_sro": {
        "raw": "nepra_ffca_sro_2353_08-12-2026.pdf",
        "url": "https://nepra.org.pk/tariff/Tariff/Notifications/2026/12%20Dec/SRO2353(I)2026%20FFCA%20XWDISCOs%20Oct-2026%20to%20Dec-2026%20Dated%2008-12-2026.PDF",
        "title": "SRO 2353(I)/2026 - FFCA XWDISCOs Oct-Dec 2026",
    },
    "oct_fca_notification": {
        "raw": "nepra_fca_October_2026_08-12-2026.pdf",
        "url": "https://nepra.org.pk/tariff/Tariff/Ex-WAPDA%20DISCOS/2026/TRF-100%20XWDISCOS%20FCA%20OCT-2026%2008-12-2026%2023131-49.PDF",
        "title": "NEPRA notification - monthly FCA October 2026 (XWDISCOs)",
    },
    "sro251": {
        "raw": "nepra_sro_251_prosumer_regs_2026.pdf",
        "url": "https://nepra.org.pk/Legislation/3-Reg/3.35%20NEPRA%20%20Prosumer%20Regulations%202026/NEPRA%20Prosumer%20Regulations%20(SRO%20251(I)2026)%2009-02-26.PDF",
        "title": "SRO 251(I)/2026 - NEPRA (Prosumer) Regulations, 2026",
    },
    "sro547": {
        "raw": "nepra_sro_547_prosumer_amendment_02-04-2026.pdf",
        "url": "https://nepra.org.pk/Legislation/3-Reg/3.35%20NEPRA%20%20Prosumer%20Regulations%202026/S.R.O%20547(1)%202026%20notification%20amendment%20in%20NEPRA%20(Prosumer)%20Regulations%2002-04-2026.PDF",
        "title": "SRO 547(I)/2026 - amendment in NEPRA (Prosumer) Regulations, 2026",
    },
    "sro1330": {
        "raw": "nepra_sro_1330_prosumer_amendment_06-08-2026.pdf",
        "url": "https://nepra.org.pk/Legislation/3-Reg/3.35%20NEPRA%20%20Prosumer%20Regulations%202026/SRO%201330(I)-2026%20Dated%2006-08-2026.pdf",
        "title": "SRO 1330(I)/2026 - amendment in NEPRA (Prosumer) Regulations, 2026",
    },
    "sro709": {
        "raw": "nepra_sro_709_prosumer_fee_28-04-2026.pdf",
        "url": "https://nepra.org.pk/Legislation/3-Reg/3.35%20NEPRA%20%20Prosumer%20Regulations%202026/SRO%20709%20-%20Fee%20for%20Prosumers%2028-04-2026.PDF",
        "title": "SRO 709(I)/2026 - fee for prosumers",
    },
    "sro1501": {
        "raw": "nepra_sro_1501_qta_sep_nov_2026.pdf",
        "url": "https://nepra.org.pk/tariff/Tariff/Notifications/2026/09%20Sep/SRO%201501(I)-2026%20Dated%2007-09-2026.pdf",
        "title": "SRO 1501(I)/2026 - periodic adjustment in tariff, 2nd quarter CY2026",
    },
    "motion": {
        "raw": "policy_power_division_motion_06-02-2026.pdf",
        "url": "https://nepra.org.pk/Admission%20Notices/2026/02%20Feb/Complete%20motion%20alogwith%20Annexs_260206_150050.pdf",
        "title": "Ministry of Energy (Power Division) motion and policy guidelines for rationalization of tariff",
    },
    "icp_review": {
        "raw": "policy_icp_semi_annual_review_06-11-2026.pdf",
        "url": "https://nepra.org.pk/tariff/Tariff/Ex-WAPDA%20DISCOS/2026/TRF-100%20XWDISCOs%20&%20K-Electric%20Semi%20Annual%20Review%20Incremental%20Consumption%20Package%2006-11-2026%2021805-22.PDF",
        "title": "NEPRA decision - semi-annual review of Incremental Consumption Package (06-11-2026)",
    },
    "bib2526": {
        "raw": "policy_budget_in_brief_2025-26.pdf",
        "url": "https://www.finance.gov.pk/budget/budget_2025_26/budget_in_brief_10062025.pdf",
        "title": "Finance Division - Budget in Brief FY2025-26",
    },
    "bib2627": {
        "raw": "policy_budget_in_brief_2026-27.pdf",
        "url": "https://www.finance.gov.pk/budget/budget_2026_27/Budget_in_Brief.pdf",
        "title": "Finance Division - Budget in Brief FY2026-27",
    },
}


def norm(text):
    return re.sub(r"\s+", " ", text or "").lower()


class Doc:
    def __init__(self, key):
        cfg = DOCS[key]
        self.key = key
        self.raw = cfg["raw"]
        self.url = cfg["url"]
        self.title = cfg["title"]
        r, path = get_raw(self.raw, self.url)
        self.path = Path(path)
        info = manifest_info(self.raw)
        self.sha = sha256_bytes(self.path.read_bytes())
        if info.get("sha256") and info["sha256"] != self.sha:
            raise RuntimeError(f"manifest hash mismatch for {self.raw}")
        self.collected_at = info.get("collected_at", "")
        with pdfplumber.open(self.path) as pdf:
            self.n_pages = len(pdf.pages)
            self.pages = [norm(p.extract_text() or "") for p in pdf.pages]
        self.text = " ".join(self.pages)

    def page_of(self, fragment):
        frag = norm(fragment)
        for i, p in enumerate(self.pages, 1):
            if frag in p:
                return i
        raise RuntimeError(f"{self.raw}: missing fragment {fragment!r}")

    def require(self, *fragments):
        for f in fragments:
            self.page_of(f)

    def meta(self):
        return {
            "source_title": self.title,
            "source_url": self.url,
            "raw_file": self.raw,
            "raw_sha256": self.sha,
            "collected_at": self.collected_at,
        }


def check_budget(doc, page_no, must, values):
    """Verify a budget line's label/values against one PDF page."""
    p = doc.pages[page_no - 1]
    if norm(must) not in p:
        raise RuntimeError(f"{doc.raw} p{page_no}: budget fragment not found: {must!r}")
    for v in values:
        s = f"{v:,}" if isinstance(v, int) else str(v)
        if s != "-" and s not in p:
            raise RuntimeError(f"{doc.raw} p{page_no}: value {s!r} not found")


def parse_int(s):
    return int(str(s).replace(",", ""))


# Budget Table-12 lines selected because they are cleanly readable in both
# documents and directly relevant to electricity demand / battery economics.
# (page, group, line_item, prior-year budget, prior-year revised, budget-year,
#  must-fragment, values-for-check)
BUDGET_ROWS = {
    "2025-26": [
        (26, "Subsidy to Power Sector", "Subsidy to Power Sector (WAPDA/PEPCO/KESC)", 1190000, 1190000, 1036136,
         "subsidy to power sector 1,190,000 1,190,000 1,036,136 (wapda/pepco/kesc)", [1190000, 1190000, 1036136]),
        (26, "Subsidy to Power Sector", "Subsidies for Tariff Differential to Agri Tube Wells in Balochistan (PEPCO)", 9500, 9500, 4000,
         "subsidies for tariff differential to agri tube 9,500 9,500 4,000 wells in balochistan (pepco)", [9500, 9500, 4000]),
        (26, "Subsidy to Power Sector", "Subsidies for Inter-DISCO Tariff Differential", 276000, 276000, 249136,
         "subsidies for inter-disco tariff differential 276,000 276,000 249,136", [276000, 276000, 249136]),
        (26, "Subsidy to Power Sector", "Subsidies for Merged District of KP erstwhile FATA", 65000, 65000, 40000,
         "subsidies for merged district of kp erstwhile 65,000 65,000 40,000 fata", [65000, 65000, 40000]),
        (26, "Subsidy to Power Sector", "Subsidies for Tariff Differential to AJK", 108000, 108000, 74000,
         "subsidies for tariff differential to ajk 108,000 108,000 74,000", [108000, 108000, 74000]),
        (26, "Subsidy to Power Sector", "Pakistan Energy Revolving Fund (PERA)", 48000, 48000, 48000,
         "pakistan energy revolving fund (pera) 48,000 48,000 48,000", [48000, 48000, 48000]),
        (26, "Subsidy to Power Sector", "Subsidies to K-Electric for Tariff Differential", 174000, 174000, 125000,
         "subsidies to k-electric for tariff differential 174,000 174,000 125,000", [174000, 174000, 125000]),
        (26, "Subsidy to Power Sector", "Subsidies to KESC for Tariff for Agriculture Tubes Wells in Balochistan", 500, 500, 1000,
         "subsidies to kesc for tariff for agriculture 500 500 1,000 tubes wells in balochistan", [500, 500, 1000]),
        (27, "Subsidy to Industries & Production", "Subsidy-Incentive on Electric Vehicle Scheme", "-", "-", 9000,
         "subsidy-incentive on electric vehicle scheme - - 9,000", [9000]),
    ],
    "2026-27": [
        (26, "Subsidy to Power Sector", "Subsidy to Power Sector (WAPDA/PEPCO/KESC)", 1036136, 893136, 830000,
         "subsidy to power sector (wapda/pepco/kesc) 1,036,136 893,136 830,000", [1036136, 893136, 830000]),
        (26, "Subsidy to Power Sector", "Subsidies for Tariff Differential to Agri Tube Wells in Balochistan (PEPCO)", 4000, 4000, 3000,
         "subsidies for tariff differential to agri tube wells in 4,000 4,000 3,000 balochistan (pepco)", [4000, 4000, 3000]),
        (26, "Subsidy to Power Sector", "Subsidies for Inter-DISCO Tariff Differential", 249136, 249136, 248000,
         "subsidies for inter-disco tariff differential 249,136 249,136 248,000", [249136, 249136, 248000]),
        (26, "Subsidy to Power Sector", "Subsidies for Merged District of KP erstwhile FATA", 40000, 40000, 34000,
         "subsidies for merged district of kp erstwhile fata 40,000 40,000 34,000", [40000, 40000, 34000]),
        (26, "Subsidy to Power Sector", "Subsidies for Tariff Differential to AJK", 74000, 74000, 81000,
         "subsidies for tariff differential to ajk 74,000 74,000 81,000", [74000, 74000, 81000]),
        (26, "Subsidy to Power Sector", "Pakistan Energy Revolving Fund (PERA)", 48000, 48000, 48000,
         "pakistan energy revolving fund (pera) 48,000 48,000 48,000", [48000, 48000, 48000]),
        (26, "Subsidy to Power Sector", "Subsidies to K-Electric for Tariff Differential", 125000, 125000, 163000,
         "subsidies to k-electric for tariff differential 125,000 125,000 163,000", [125000, 125000, 163000]),
        (26, "Subsidy to Power Sector", "Subsidies to KESC for Tariff for Agriculture Tubes Wells in Balochistan", 1000, 1000, 1000,
         "subsidies to kesc for tariff for agriculture tubes 1,000 1,000 1,000 wells in balochistan", [1000, 1000, 1000]),
        (26, "Subsidy to Industries & Production", "Subsidy-Incentive on Electric Vehicle Scheme", 9000, 9000, 8000,
         "subsidy-incentive on electric vehicle scheme 9,000 9,000 8,000", [9000, 9000, 8000]),
    ],
}


EVENT_FIELDS = [
    "event_id", "policy_name", "policy_type", "applicable_product_or_sector",
    "eligible_beneficiaries", "amount_or_rate", "amount_unit", "effective_from",
    "effective_to", "announced_date", "status", "verification_status",
    "conditions", "source_title", "source_url", "page_ref", "raw_file",
    "raw_sha256", "collected_at", "note",
]


def event(doc, **kw):
    row = {k: "" for k in EVENT_FIELDS}
    row.update(kw)
    row.update(doc.meta())
    return row


def main():
    docs = {k: Doc(k) for k in DOCS}

    # ---- verify key facts before building events ----
    ffca, ffca_sro, oct_not = docs["ffca_decision"], docs["ffca_sro"], docs["oct_fca_notification"]
    ffca.require("works out as Rs.2.86/kWh", "Oct-2026 to Dec-2026")
    ffca_sro.require("2.86", "oct-2026 to dec-2026")
    oct_not.require(
        "fuel charges adjustment for october 2026 rs.2.4155/kwh",
        "forward-looking fuel cost adjustment (ffca)",
        "except lifeline consumers, electric vehicle charging stations (evcs) and pre-paid electricity consumers",
        "shall be applicable to consumption falling under incremental consumption package",
        "billed during billing month of december 2026",
    )
    ffca_p = ffca.page_of("works out as Rs.2.86/kWh")
    oct_p = oct_not.page_of("except lifeline consumers, electric vehicle charging stations")
    ffca_sro.require("08th", "day of december 2026",
                     "forward-looking fuel charges adjustment for period of october 2026 to december 2026",
                     "xwdisco")

    sro1501 = docs["sro1501"]
    sro1501.require(
        "uniform rate of rs.0.5194/kwh",
        "september to november 2026",
        "except lifeline consumers, units billed for incremental consumption package, and prepaid consumers",
        "overall positive adjustment of rs. 12,669 million",
        "rs.25.32/kwh and rs.8.13/kwh",
        "07th day of september 2026",
    )
    qta_p = sro1501.page_of("uniform rate of rs.0.5194/kwh")
    export_p = sro1501.page_of("rs.25.32/kwh and rs.8.13/kwh")

    sro251 = docs["sro251"]
    sro251.require(
        "national electric power regulatory authority (prosumer) regulations, 2026",
        "day of february, 2026",
        "they shall come into force at once",
        "14. billing",
        "national average energy purchase price",
        "21. savings and repeal",
        "net meteiing regulations, 2015",
        "till the expiry of the term of their agreement",
    )
    sro251_p14 = sro251.page_of("14. billing")
    sro251_p21 = sro251.page_of("21. savings and repeal")

    sro547 = docs["sro547"]
    # The official PDF is a scan with no text layer. Verify that fact, then rely on
    # the manually read page image (see README and note).
    if sro547.n_pages != 1 or any(p.strip() for p in sro547.pages):
        raise RuntimeError("SRO 547 PDF layout changed; re-read the rendered page before trusting manual row")

    sro1330 = docs["sro1330"]
    sro1330.require(
        "06th day of august, 2026",
        "25 kw or below capacity shall not be required to seek concurrence from the authority",
        "concerned licensee shall accord its approval",
    )
    sro709 = docs["sro709"]
    sro709.require(
        "28th",
        "day of april, 2026",
        "25kw or less nil",
        "rs. 1000/- per kw",
        "deemed to be effective from february, 2026",
    )

    motion = docs["motion"]
    motion.require(
        "06th february , 2026",
        "already budgeted tariff differential subsidy of rs 249 billion",
        "fixed charges for all domestic consumers, exceapt lifeline consumers is introduced/revised",
    )

    icp = docs["icp_review"]
    icp.require(
        "semi-annual review of the incremental consumption",
        "rate of pkr 22.98/kwh",
        "december 2023 to novcmbcr 2024",
        "approved for a period of three years",
        "november 06, 2026",
        "casting vote",
    )
    icp_p = icp.page_of("rate of pkr 22.98/kwh")

    # ---- budget rows ----
    budget_rows, budget_events = [], []
    for doc_fy, rows in BUDGET_ROWS.items():
        doc = docs["bib2526" if doc_fy == "2025-26" else "bib2627"]
        for (page_no, group, item, prior_b, prior_r, year_b, must, vals) in rows:
            check_budget(doc, page_no, must, vals)
            budget_rows.append({
                "budget_document_fiscal_year": doc_fy,
                "page_number": page_no,
                "subsidy_group": group,
                "line_item": item,
                "prior_year_budget_rs_million": prior_b,
                "prior_year_revised_rs_million": prior_r,
                "budget_year_rs_million": year_b,
                "source_document": doc.raw,
                "source_url": doc.url,
                "raw_file": doc.raw,
                "raw_sha256": doc.sha,
                "collected_at": doc.collected_at,
                "note": "Budget allocation as printed in Budget in Brief Table 12; not verified disbursement",
            })
        # Headline budget allocations also appear as policy events so the
        # policy table can be read without joining another file.
        for (page_no, group, item, prior_b, prior_r, year_b, must, vals) in rows:
            if item not in (
                "Subsidy to Power Sector (WAPDA/PEPCO/KESC)",
                "Subsidies for Inter-DISCO Tariff Differential",
                "Subsidies to K-Electric for Tariff Differential",
                "Subsidy-Incentive on Electric Vehicle Scheme",
            ):
                continue
            slug = {"Subsidy to Power Sector (WAPDA/PEPCO/KESC)": "power_sector_total",
                    "Subsidies for Inter-DISCO Tariff Differential": "inter_disco_tds",
                    "Subsidies to K-Electric for Tariff Differential": "ke_tds",
                    "Subsidy-Incentive on Electric Vehicle Scheme": "ev_scheme"}[item]
            fy_start = f"{doc_fy.split('-')[0]}-07-01"
            fy_end = f"{int(doc_fy.split('-')[0]) + 1}-06-30"
            is_ev = slug == "ev_scheme"
            budget_events.append(event(
                doc,
                event_id=f"budget_{slug}_fy{doc_fy}",
                policy_name=f"{item} - FY{doc_fy} budget allocation",
                policy_type="ev_subsidy_budget_allocation" if is_ev else "power_sector_subsidy_budget_allocation",
                applicable_product_or_sector="Electric Vehicle Scheme" if is_ev else "Electricity sector (WAPDA/PEPCO/KESC; tariff differential)",
                eligible_beneficiaries="EV scheme (eligibility and disbursement not verified here)" if is_ev else "Power sector / DISCOs / K-Electric (budget classification; disbursement not verified here)",
                amount_or_rate=str(year_b),
                amount_unit="PKR million (budget allocation)",
                effective_from=fy_start,
                effective_to=fy_end,
                announced_date="",
                status="budgeted_not_verified_disbursed",
                verification_status="official_pdf_parsed_table12",
                conditions=f"Budget-year allocation for FY{doc_fy}; prior-year budget and revised figures in policy_budget_subsidies.csv. Not proof of actual spending or of a specific consumer/subsidy rate.",
                page_ref=f"Table 12, p{page_no}",
                note=f"Finance Division Budget in Brief FY{doc_fy}; budget allocation only.",
            ))

    events = []

    # 1. FFCA Oct-Dec 2026
    events.append(event(
        ffca,
        event_id="ffca_xwdisco_ke_oct_dec_2026",
        policy_name="Forward-looking Fuel Charges Adjustment (FFCA) for Oct-Dec 2026",
        policy_type="fuel_charges_adjustment",
        applicable_product_or_sector="Electricity tariff - XWDISCOs and K-Electric consumers",
        eligible_beneficiaries="All consumer categories of XWDISCOs and K-Electric except lifeline consumers, Electric Vehicle Charging Stations (EVCS), and pre-paid consumers who opted for pre-paid tariff",
        amount_or_rate="2.86",
        amount_unit="PKR/kWh",
        effective_from="2026-10-01",
        effective_to="2026-12-31",
        announced_date="2026-12-08",
        status="active_notified",
        verification_status="official_pdf_parsed_and_checked_sro_number_ocr_garbled",
        conditions="Consumption months Oct-Dec 2026, billed Dec 2026-Feb 2027 respectively; shown separately in bills; excludes lifeline, EVCS and pre-paid opt-in consumers; applies to consumption under Incremental Consumption Package; if Dec 2026 bills were issued before notification, apply in the subsequent month (per Oct 2026 monthly FCA notification).",
        page_ref=f"FFCA decision p{ffca_p}; SRO 2353(I)/2026 (SRO number from NEPRA official listing/URL; OCR in PDF garbled); Oct 2026 FCA notification p{oct_p}",
        note="Matches nepra_ffca.csv. Monthly Oct 2026 FCA was determined at Rs 2.4155/kWh but is not separately charged during the FFCA control period. FFCA applies to KE consumers as well.",
    ))

    # 2. Q2 CY2026 quarterly adjustment
    events.append(event(
        sro1501,
        event_id="qta_q2_cy2026_sep_nov_2026",
        policy_name="Quarterly tariff adjustment (2nd Quarter CY2026) - XWDISCOs",
        policy_type="quarterly_tariff_adjustment",
        applicable_product_or_sector="Electricity tariff - XWDISCOs consumers",
        eligible_beneficiaries="All consumer categories except lifeline consumers, units billed under Incremental Consumption Package, and pre-paid consumers",
        amount_or_rate="0.5194",
        amount_unit="PKR/kWh",
        effective_from="2026-09-01",
        effective_to="2026-11-30",
        announced_date="2026-09-07",
        status="active_notified",
        verification_status="official_pdf_parsed_and_checked",
        conditions="Billed over 3 months Sep-Nov 2026 at a uniform rate; overall positive adjustment Rs 12,669 million for 2nd quarter CY2026; exclusions as stated.",
        page_ref=f"Notification p{qta_p} (also pp. 9-10)",
        note="SRO 1501(I)/2026 dated 07-09-2026. Quarterly adjustment is separate from monthly FCA/FFCA.",
    ))

    # 3. Prosumer export credit rates used in Q2 CY2026
    events.append(event(
        sro1501,
        event_id="prosumer_export_credit_rates_q2_cy2026",
        policy_name="Export credit rates for net-metering and net-billing prosumers used in Q2 CY2026 adjustment",
        policy_type="prosumer_export_credit_rate",
        applicable_product_or_sector="Distributed solar / prosumer exports to XWDISCOs",
        eligible_beneficiaries="Net-metering prosumers (Rs 25.32/kWh) and net-billing prosumers (Rs 8.13/kWh)",
        amount_or_rate="25.32 (net-metering); 8.13 (net-billing)",
        amount_unit="PKR/kWh",
        effective_from="",
        effective_to="",
        announced_date="2026-09-07",
        status="notified_rate_used_in_q2_cy2026_decision",
        verification_status="official_pdf_parsed_and_checked",
        conditions="Cost of net-metering and net-billing units exported to XWDISCOs accounted at Rs 25.32/kWh and Rs 8.13/kWh as per Notified National Average Power Purchase Price for quarter Apr-Jun 2026 (Power Purchase Price decision notified w.e.f. 01-01-2026).",
        page_ref=f"p{export_p}",
        note="These are export credit / power purchase values, not retail tariffs. Check later determinations for current rates.",
    ))

    # 4. SRO 251 Prosumer Regulations 2026
    events.append(event(
        sro251,
        event_id="prosumer_regulations_2026_sro251",
        policy_name="NEPRA (Prosumer) Regulations, 2026 (SRO 251(I)/2026)",
        policy_type="prosumer_regulation",
        applicable_product_or_sector="Distributed generation / rooftop solar prosumers (1 kW to 1 MW)",
        eligible_beneficiaries="Prosumers / distributed generators; new arrangements under net billing",
        amount_or_rate="Net billing: exports credited at national average energy purchase price",
        amount_unit="mechanism",
        effective_from="2026-02-09",
        effective_to="",
        announced_date="2026-02-09",
        status="in_force_amended_by_sro_547_2026",
        verification_status="official_pdf_parsed_ocr_text_layer_with_errors",
        conditions="Reg 14: imports billed at applicable tariff; exports credited at national average energy purchase price; net credit carried to next billing cycle or paid quarterly. Reg 21: repeals 2015 net-metering regulations; existing agreements were addressed in reg 21(2), later substituted by SRO 547(I)/2026.",
        page_ref=f"Notification p1; reg 14 p{sro251_p14}; reg 21 p{sro251_p21}",
        note="PDF text layer is OCR with errors; key clauses were read in context. Net billing replaces net metering for new arrangements.",
    ))

    # 5. SRO 547
    events.append(event(
        sro547,
        event_id="prosumer_regulations_amendment_sro547",
        policy_name="SRO 547(I)/2026 amendment to Prosumer Regulations 2026 - existing net-metering agreements",
        policy_type="prosumer_regulation_amendment",
        applicable_product_or_sector="Existing distributed generation prosumers with agreements under repealed 2015 regulations",
        eligible_beneficiaries="Distributed generators with valid agreements executed under the repealed regulations before commencement of the 2026 regulations",
        amount_or_rate="Billed per rate and mechanism of repealed regulations till expiry of agreement term",
        amount_unit="mechanism",
        effective_from="2026-02-09",
        effective_to="",
        announced_date="2026-04-02",
        status="in_force",
        verification_status="manually_read_from_rendered_official_pdf_scan_no_text_layer",
        conditions="Substitutes reg 21(2) and proviso: approvals/licences/concurrences and agreements under repealed regulations before commencement remain protected; savings cease on material modification of DG facility resulting in change to maximum electrical output; deemed effective 09-02-2026.",
        page_ref="p1",
        note="Official PDF is a 1-page scan with an empty text layer. Text was read visually from the rendered page on 2026-12-21; no OCR text was used. Confirms old net-metering rate/mechanism continues for existing valid agreements until expiry.",
    ))

    # 6. SRO 1330
    events.append(event(
        sro1330,
        event_id="prosumer_amendment_sro1330_25kw",
        policy_name="SRO 1330(I)/2026 amendment - prosumer approval for 25 kW or below",
        policy_type="prosumer_regulation_amendment",
        applicable_product_or_sector="Distributed generation prosumers up to 25 kW",
        eligible_beneficiaries="Prosumers with a DG facility of 25 kW or below; concerned licensee accords approval",
        amount_or_rate="No NEPRA concurrence required for 25 kW or below; licensee approval",
        amount_unit="procedural",
        effective_from="2026-08-06",
        effective_to="",
        announced_date="2026-08-06",
        status="in_force",
        verification_status="official_pdf_parsed_and_checked",
        conditions="Amends reg 3(11) and reg 4(1) and 4(4) of the Prosumer Regulations 2026; inserts 'or approval'; second proviso to reg 4(1): prosumer having DG facility of 25 kW or below not required to seek concurrence from Authority and concerned licensee shall accord approval.",
        page_ref="p1",
        note="SRO 1330(I)/2026 dated 06-08-2026.",
    ))

    # 7. SRO 709 fee
    events.append(event(
        sro709,
        event_id="prosumer_fee_sro709",
        policy_name="SRO 709(I)/2026 - prosumer concurrence application fee",
        policy_type="prosumer_fee",
        applicable_product_or_sector="Prosumers applying for NEPRA concurrence",
        eligible_beneficiaries="25 kW or less: Nil fee; above 25 kW: Rs 1,000 per kW one-time",
        amount_or_rate="Nil (25 kW or less); PKR 1,000 per kW one-time (>25 kW)",
        amount_unit="PKR/kW one-time / nil",
        effective_from="2026-02-01",
        effective_to="",
        announced_date="2026-04-28",
        status="in_force",
        verification_status="official_pdf_parsed_ocr_text_layer_with_errors",
        conditions="Fee under Schedule-IV read with reg 4(2)(b) of Prosumer Regulations 2026, paid in favour of NEPRA; notification deemed effective from February 2026.",
        page_ref="p1",
        note="OCR of the SRO number in the PDF is garbled; SRO number 709(I)/2026 is taken from the official NEPRA URL/file name. Fee table and effective date are legible.",
    ))

    # 8. Power Division motion
    events.append(event(
        motion,
        event_id="power_division_tariff_motion_feb2026",
        policy_name="Federal Government motion and policy guidelines for rationalization of tariff (Feb 2026)",
        policy_type="tariff_policy_guideline",
        applicable_product_or_sector="XWDISCOs and K-Electric consumer-end tariffs; domestic fixed charges; tariff differential subsidy",
        eligible_beneficiaries="Domestic consumers except lifeline (fixed charges); uniform tariff within budgeted tariff differential subsidy",
        amount_or_rate="Within already budgeted tariff differential subsidy of Rs 249 billion; fixed charges introduced/revised for all domestic consumers except lifeline",
        amount_unit="policy guideline (PKR billion subsidy ceiling referenced)",
        effective_from="",
        effective_to="",
        announced_date="2026-02-06",
        status="motion_policy_guideline_implementation_to_verify",
        verification_status="official_pdf_parsed_ocr_text_layer_with_errors",
        conditions="Motion under NEPRA Act sections 7 and 31 referring to Multi Year Tariff determinations dated 07-01-2026 and 12-01-2026 and SROs 41-52(I)/2026 dated 13-01-2026; proposes uniform tariff within budgeted TDS Rs 249bn and fixed charges for all domestic consumers except lifeline; separate motion for KE consumer-end tariff.",
        page_ref="p1",
        note="Policy guideline, not proof of a specific final tariff schedule or fixed-charge amount; check NEPRA tariff notifications for implemented rates.",
    ))

    # 9. Incremental Consumption Package review
    events.append(event(
        icp,
        event_id="incremental_consumption_package_review_nov2026",
        policy_name="Incremental Consumption Package for industrial and private agricultural consumers - semi-annual review",
        policy_type="industrial_agriculture_tariff_package",
        applicable_product_or_sector="Industrial and private agricultural electricity consumers of XWDISCOs and K-Electric",
        eligible_beneficiaries="Eligible industrial and private agricultural consumers (including Time-of-Use and non-ToU) with eligible incremental consumption over the reference period",
        amount_or_rate="22.98",
        amount_unit="PKR/kWh on eligible incremental consumption over reference consumption",
        effective_from="2025-12-10",
        effective_to="",
        announced_date="2026-11-06",
        status="review_decision_issued_implementation_to_verify",
        verification_status="official_pdf_parsed_ocr_text_layer_with_errors",
        conditions="Original package approved 09-12-2025, notified by SRO 2409(I)/2025 dated 10-12-2025, for three years on billing-month basis; reference consumption Dec 2023-Nov 2024; semi-annual review decision dated 06-11-2026 includes dissent notes and Chairman's casting vote in favour of First Opinion; check gazette notification for final implemented rate.",
        page_ref=f"Decision pp. 1-3 (background, p{icp_p}); review decision 06-11-2026",
        note="Context for how FFCA and quarterly adjustments treat incremental package units; not a battery-specific subsidy.",
    ))

    events.extend(budget_events)

    budget_cols = ["budget_document_fiscal_year", "page_number", "subsidy_group",
                   "line_item", "prior_year_budget_rs_million",
                   "prior_year_revised_rs_million", "budget_year_rs_million",
                   "source_document", "source_url", "raw_file", "raw_sha256",
                   "collected_at", "note"]
    write_csv("policy_subsidy_events.csv", events, fieldnames=EVENT_FIELDS)
    write_csv("policy_budget_subsidies.csv", budget_rows, fieldnames=budget_cols)


if __name__ == "__main__":
    main()
