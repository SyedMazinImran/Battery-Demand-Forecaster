"""NEPRA decision index + the DETERMINED monthly fuel charges adjustment (FCA).

Each decision PDF states two figures: the one CPPA-G ASKED FOR (first) and the one
NEPRA DETERMINED (in the notification at the end). We take the last one.
The PDFs are scans with an OCR text layer, so every value is arithmetic-checked.
"""
import io
import re
import time
from urllib.parse import urljoin

import pdfplumber
from bs4 import BeautifulSoup

from .common import fetch, save_raw, write_csv

INDEX = "https://nepra.org.pk/tariff/Distribution%20K-Electric.php"
SINCE = 2025
TRIPLET = re.compile(
    r"Actual\s+Fuel\s+Charges\s+Component.{0,80}?(\d{1,2}\.\d{4}).{0,120}?"
    r"Reference\s+Fuel\s+Charges.{0,120}?(\d{1,2}\.\d{4}).{0,160}?"
    r"Fuel\s*Charges?\s*Adjustment.{0,80}?(\d{1,2}\.\d{4})", re.S | re.I)


def parse_fca(text):
    """Return the DETERMINED FCA with a confidence label, or None.

    A decision quotes the CPPA-G request first; NEPRA's own figure comes later.
      parsed        >=2 matches and the last differs from the first (request vs determined)
      parsed_CHECK  >=2 identical matches: cannot tell request from determined; verify by hand
      None          a single match is probably only the request -> manual review
    """
    found = []
    for a, r, f in TRIPLET.findall(text):
        actual, ref, adj = float(a), float(r), float(f)
        diff = round(actual - ref, 4)
        if abs(abs(diff) - adj) <= 0.001:  # arithmetic check guards against OCR slips
            found.append((actual, ref, adj if diff >= 0 else -adj))
    if len(found) < 2:
        return None
    actual, ref, adj = found[-1]
    return {"actual": actual, "reference": ref, "fca_rs_per_kwh": adj,
            "confidence": "parsed" if found[-1] != found[0] else "parsed_CHECK"}


def list_decisions():
    soup = BeautifulSoup(fetch(INDEX).content, "lxml")
    rows = {}
    for tr in soup.find_all("tr"):
        cells = tr.find_all("td", recursive=False)
        link = tr.find("a", href=True)
        if len(cells) < 3 or not link:
            continue
        date = cells[0].get_text(strip=True)
        title = " ".join(cells[1].get_text(" ", strip=True).split())
        if re.fullmatch(r"\d\d-\d\d-\d{4}", date) and int(date[-4:]) >= SINCE:
            url = urljoin(INDEX, link["href"])
            rows[url] = {"decision_date": date, "title": title, "url": url}
    return list(rows.values())


def main():
    decisions = list_decisions()
    write_csv("nepra_decisions.csv", decisions)
    values = []
    for d in decisions:
        t = d["title"]
        m = re.search(r"Fuel Charges Adjustments?\W+for the month of\W+([A-Za-z]+ \d{4})", t, re.I)
        if not m or "forward" in t.lower():
            continue
        r = fetch(d["url"])
        save_raw(f"nepra_fca_{m.group(1).replace(' ', '_')}_{d['decision_date']}.pdf", r)
        with pdfplumber.open(io.BytesIO(r.content)) as pdf:
            text = "\n".join(p.extract_text() or "" for p in pdf.pages)
        v = parse_fca(text)
        status = v.pop("confidence") if v else "MANUAL_REVIEW"
        v = v or {"actual": "", "reference": "", "fca_rs_per_kwh": ""}
        values.append({"consumption_month": m.group(1), "decision_date": d["decision_date"], **v,
                       "status": status, "url": d["url"]})
        time.sleep(2)
    write_csv("nepra_fca.csv", values)


if __name__ == "__main__":
    main()
