"""FBR Pakistan Customs Tariff (PCT) & Fifth Schedule scraper for battery import duties."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

import pandas as pd
import pdfplumber
import pypdfium2 as pdfium
import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

FBR_TARIFF_PAGE = "https://www.fbr.gov.pk/categ/customs-tariff/51149/70853/131188"
FBR_VALUATIONS_URL = "https://www.fbr.gov.pk/showvaluations"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
}

TARGET_HS_PREFIXES = ("8506.5000", "8507.")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def discover_fbr_tariff_pdfs(timeout: int = 20) -> list[dict[str, str]]:
    """Discover Pakistan Customs Tariff and Fifth Schedule PDF links from FBR."""
    resp = requests.get(FBR_TARIFF_PAGE, headers=HEADERS, timeout=timeout)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "lxml")

    discovered: list[dict[str, str]] = []
    seen: set[str] = set()
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if ".pdf" not in href.lower():
            continue
        full_url = urljoin(FBR_TARIFF_PAGE, href)
        if full_url in seen:
            continue
        seen.add(full_url)
        filename = Path(urlparse(full_url).path).name
        label = " ".join(a.get_text().split()) or filename
        low = filename.lower()
        if "fifth" in low:
            doc_kind = "Fifth_Schedule"
        elif "tariff" in low:
            doc_kind = "Customs_Tariff"
        else:
            doc_kind = "Other"

        year_match = re.search(r"(20\d{2}[-–]\d{2})", filename)
        fiscal_year = year_match.group(1) if year_match else None

        discovered.append(
            {
                "pdf_url": full_url,
                "filename": filename,
                "label": label,
                "doc_kind": doc_kind,
                "fiscal_year": fiscal_year or "",
            }
        )
    return discovered


def _find_matching_pages_fast(pdf_path: Path, needles: tuple[str, ...]) -> list[int]:
    """Use pypdfium2 to quickly locate 0-based page indices containing any needle."""
    matches: list[int] = []
    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        for idx in range(len(doc)):
            page = doc[idx]
            textpage = page.get_textpage()
            text = textpage.get_text_range().lower()
            if any(n.lower() in text for n in needles):
                matches.append(idx)
    finally:
        doc.close()
    return matches


def _parse_tariff_lines(pdf_path: Path, fiscal_year: str, source_url: str, collected_at: str) -> list[dict[str, Any]]:
    """Extract HS 8507 / 8506.5000 duty rows from a Pakistan Customs Tariff PDF."""
    page_indices = _find_matching_pages_fast(pdf_path, TARGET_HS_PREFIXES)
    rows: list[dict[str, Any]] = []

    with pdfplumber.open(pdf_path) as pdf:
        for idx in page_indices:
            text = pdf.pages[idx].extract_text() or ""
            for line in text.splitlines():
                m = re.match(
                    r"^\s*(8506\.5000|8507\.\d{4})\s+(.+?)\s+(\d+(?:\.\d+)?)\s*$",
                    line.strip(),
                )
                if m:
                    pct_code, desc, cd_pct = m.groups()
                    rows.append(
                        {
                            "fiscal_year": fiscal_year,
                            "pct_code": pct_code,
                            "description": desc.strip(" -"),
                            "customs_duty_pct": float(cd_pct),
                            "page_number": idx + 1,
                            "source_document": pdf_path.name,
                            "source_url": source_url,
                            "collected_at": collected_at,
                        }
                    )
    return rows


def collect_fbr_data(
    include_kinds: tuple[str, ...] = ("Customs_Tariff", "Fifth_Schedule"),
    max_pdfs: int = 4,
    raw_dir: Path | str = Path("data/raw/fbr"),
    processed_dir: Path | str = Path("data/processed"),
    timeout: int = 60,
) -> pd.DataFrame:
    """Download FBR Customs Tariff / Fifth Schedule PDFs and extract battery duty rows."""
    raw_path = Path(raw_dir)
    pdf_dir = raw_path / "pdfs"
    processed_path = Path(processed_dir)
    pdf_dir.mkdir(parents=True, exist_ok=True)
    processed_path.mkdir(parents=True, exist_ok=True)

    manifest_file = raw_path / "fbr_manifest.json"
    existing_manifest: dict[str, dict[str, Any]] = {}
    if manifest_file.exists():
        try:
            for item in json.loads(manifest_file.read_text(encoding="utf-8")):
                existing_manifest[item["pdf_url"]] = item
        except Exception:
            existing_manifest = {}

    discovered = [
        d for d in discover_fbr_tariff_pdfs(timeout=timeout) if d["doc_kind"] in include_kinds
    ]
    logger.info("Discovered %d FBR tariff/schedule PDFs.", len(discovered))

    collected_at = datetime.now(timezone.utc).isoformat()
    all_rows: list[dict[str, Any]] = []

    for item in discovered[:max_pdfs]:
        pdf_url = item["pdf_url"]
        local_pdf = pdf_dir / item["filename"]

        if pdf_url in existing_manifest and local_pdf.exists():
            sha256 = existing_manifest[pdf_url]["sha256"]
        else:
            try:
                resp = requests.get(pdf_url, headers=HEADERS, timeout=timeout)
                resp.raise_for_status()
                content = resp.content
                sha256 = _sha256_bytes(content)
                local_pdf.write_bytes(content)
            except requests.RequestException as exc:
                logger.warning("Failed to download %s: %s", pdf_url, exc)
                continue

        existing_manifest[pdf_url] = {
            **item,
            "sha256": sha256,
            "local_path": str(local_pdf),
            "collected_at": collected_at,
        }

        if item["doc_kind"] == "Customs_Tariff":
            rows = _parse_tariff_lines(
                local_pdf,
                fiscal_year=item["fiscal_year"],
                source_url=pdf_url,
                collected_at=collected_at,
            )
            all_rows.extend(rows)

    manifest_file.write_text(
        json.dumps(list(existing_manifest.values()), indent=2), encoding="utf-8"
    )

    df = pd.DataFrame(all_rows)
    out_csv = processed_path / "fbr_battery_import_duties.csv"
    df.to_csv(out_csv, index=False)
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    df = collect_fbr_data(max_pdfs=4)
    print(f"Extracted {len(df)} battery tariff rows from FBR.")
    if not df.empty:
        print(
            df[["fiscal_year", "pct_code", "description", "customs_duty_pct"]].to_string(
                index=False
            )
        )
