"""K-Electric SCHEDULED load-shedding (not actual outages), per feeder.

Usage: python -m collectors.ke_loadshed [pdf_url ...]
Get newer URLs from KE's Load-Shed / Maintenance Schedule page on ke.com.pk.
"""
import io
import re
import sys

import pdfplumber

from .common import fetch, save_raw, write_csv

KNOWN = ["https://ke.com.pk/wp-content/uploads/2026/04/LSMApril2026.pdf",
         "https://ke.com.pk/wp-content/uploads/2026/08/LSMnew-PDF-Aug-5th.pdf"]
ROW = re.compile(r"^(.+?)\s+((?:\d{4}\s*\\?~\s*\d{4}\s*)+)(?:0\s*)?$")
SLOT = re.compile(r"(\d\d)(\d\d)\s*\\?~\s*(\d\d)(\d\d)")


def hours(slots):
    total = 0
    for h1, m1, h2, m2 in slots:
        total += (int(h2) * 60 + int(m2) - int(h1) * 60 - int(m1)) % 1440  # handles midnight
    return round(total / 60, 2)


def parse_text(text):
    eff = re.search(r"applicable\s+from\s+(\d{1,2}(?:st|nd|rd|th)?\s+\w+,?\s+\d{4})", text, re.I)
    rows = []
    for line in text.splitlines():
        m = ROW.match(line.strip())
        if m:
            slots = SLOT.findall(m.group(2))
            rows.append({"effective_from": eff.group(1) if eff else "",
                         "feeder_and_grid": m.group(1), "cycles": len(slots),
                         "scheduled_hours_per_day": hours(slots)})
    return rows


def main(urls):
    rows = []
    for url in urls:
        r = fetch(url)
        save_raw("ke_" + url.rsplit("/", 1)[-1], r)
        with pdfplumber.open(io.BytesIO(r.content)) as pdf:
            text = "\n".join(p.extract_text() or "" for p in pdf.pages)
        found = parse_text(text)
        print(url, "->", len(found), "feeders")
        rows += [{**x, "source_url": url} for x in found]
    write_csv("ke_loadshed.csv", rows)


if __name__ == "__main__":
    main(sys.argv[1:] or KNOWN)
