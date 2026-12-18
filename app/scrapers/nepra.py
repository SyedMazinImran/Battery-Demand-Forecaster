"""NEPRA tariff, Fuel Charges Adjustment (FCA), and SRO document scraper & PDF extractor."""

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
import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

NEPRA_BASE_URL = "https://nepra.org.pk/"
NEPRA_PAGES = [
    "https://nepra.org.pk/",
    "https://nepra.org.pk/tariff/Distribution%20K-Electric.php",
    "https://nepra.org.pk/tariff/Distribution%20XWDISCOs.php",
]

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
}

RELEVANT_KEYWORDS = (
    "fca",
    "ffca",
    "mfpa",
    "fpa",
    "qtr",
    "quarter",
    "periodic",
    "adjustment",
    "sro",
    "tariff",
    "xwdisco",
    "k-electric",
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _classify_doc_type(text: str) -> str:
    low = text.lower()
    if "ffca" in low or "forward" in low:
        return "FFCA"
    if "fca" in low or "mfpa" in low or "fpa" in low or "fuel charges adjustment" in low:
        return "FCA"
    if "qtr" in low or "quarter" in low or "periodic adjustment" in low:
        return "QTA"
    if "sro" in low:
        return "SRO"
    return "Tariff_Other"


def _detect_scope(text: str) -> str:
    low = text.lower()
    for disco in (
        "k-electric",
        "kelectric",
        "lesco",
        "iesco",
        "mepco",
        "fesco",
        "gepco",
        "pesco",
        "hesco",
        "sepco",
        "qesco",
        "tesco",
        "hazeco",
    ):
        if disco in low:
            return disco.upper().replace("KELECTRIC", "K-ELECTRIC")
    if "xwdisco" in low or "ex-wapda" in low or "xw-disco" in low:
        return "XWDISCOs"
    return "National/Other"


def _extract_date_from_filename(filename: str) -> str | None:
    m = re.search(r"(\d{2})[-.](\d{2})[-.](\d{4})", filename)
    if m:
        day, month, year = m.groups()
        try:
            return datetime(int(year), int(month), int(day)).date().isoformat()
        except ValueError:
            return None
    return None


def _extract_fca_metrics(pdf_path: Path) -> dict[str, Any]:
    """Extract key text and FCA numeric values from the first few pages of a NEPRA PDF."""
    pages_text: list[str] = []
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages[:4]:
                txt = page.extract_text() or ""
                if txt:
                    pages_text.append(txt)
    except Exception as exc:
        logger.warning("Failed to parse PDF %s: %s", pdf_path.name, exc)
        return {"parse_status": f"error: {exc}"}

    combined = "\n".join(pages_text)
    flat = " ".join(combined.split())

    def _find_rate(pattern: str) -> float | None:
        m = re.search(pattern, flat, re.IGNORECASE)
        if not m:
            return None
        try:
            return float(m.group(1).replace(",", ""))
        except ValueError:
            return None

    actual_fuel = _find_rate(
        r"Actual\s+(?:Average\s+)?Fuel\s+Charges\s+Component.*?Rs\.?\s*([-+]?\d+(?:\.\d+)?)\s*/?\s*[fk]?kWh"
    )
    ref_fuel = _find_rate(
        r"Reference\s+Fuel\s+Charges\s+Component.*?Rs\.?\s*([-+]?\d+(?:\.\d+)?)\s*/?\s*[fk]?kWh"
    )
    fca_rate = _find_rate(
        r"Fuel\s+Charges\s+Adjustment\s+for\s+[A-Za-z]+\s+\d{4}.*?Rs\.?\s*([-+]?\d+(?:\.\d+)?)\s*/?\s*[fk]?kWh"
    )

    period_match = re.search(
        r"(?:for\s+the\s+month\s+of|month\s+of)\s+([A-Za-z]+\s*\d{4})",
        flat,
        re.IGNORECASE,
    )
    applicable_period = period_match.group(1).strip() if period_match else None

    return {
        "parse_status": "ok" if combined.strip() else "scanned_or_empty",
        "applicable_period": applicable_period,
        "actual_fuel_cost_rs_kwh": actual_fuel,
        "reference_fuel_cost_rs_kwh": ref_fuel,
        "fca_rs_kwh": fca_rate,
        "text_preview": flat[:300],
    }


def discover_nepra_pdfs(
    pages: list[str] | None = None,
    timeout: int = 20,
) -> list[dict[str, str]]:
    """Discover relevant tariff/FCA/SRO PDF links from NEPRA pages."""
    target_pages = pages or NEPRA_PAGES
    seen_urls: set[str] = set()
    discovered: list[dict[str, str]] = []

    for page_url in target_pages:
        try:
            resp = requests.get(page_url, headers=HEADERS, timeout=timeout)
            resp.raise_for_status()
        except requests.RequestException as exc:
            logger.warning("Failed to fetch NEPRA page %s: %s", page_url, exc)
            continue

        soup = BeautifulSoup(resp.text, "lxml")
        for a in soup.find_all("a", href=True):
            href = a["href"].strip()
            if ".pdf" not in href.lower():
                continue
            full_url = urljoin(page_url, href)
            if full_url in seen_urls:
                continue

            link_text = " ".join(a.get_text().split())
            combined_label = f"{link_text} {full_url}".lower()
            if not any(kw in combined_label for kw in RELEVANT_KEYWORDS):
                continue

            seen_urls.add(full_url)
            filename = Path(urlparse(full_url).path).name.replace("%20", " ")
            discovered.append(
                {
                    "source_page": page_url,
                    "pdf_url": full_url,
                    "filename": filename,
                    "link_text": link_text,
                }
            )

    return discovered


def collect_nepra_data(
    max_pdfs: int = 25,
    raw_dir: Path | str = Path("data/raw/nepra"),
    processed_dir: Path | str = Path("data/processed"),
    timeout: int = 30,
) -> pd.DataFrame:
    """Download NEPRA tariff/FCA PDFs (with hash deduplication) and extract structured records."""
    raw_path = Path(raw_dir)
    pdf_dir = raw_path / "pdfs"
    processed_path = Path(processed_dir)
    pdf_dir.mkdir(parents=True, exist_ok=True)
    processed_path.mkdir(parents=True, exist_ok=True)

    manifest_file = raw_path / "nepra_manifest.json"
    existing_manifest: dict[str, dict[str, Any]] = {}
    if manifest_file.exists():
        try:
            for item in json.loads(manifest_file.read_text(encoding="utf-8")):
                existing_manifest[item["pdf_url"]] = item
        except Exception:
            existing_manifest = {}

    discovered = discover_nepra_pdfs()
    logger.info("Discovered %d relevant NEPRA PDF links.", len(discovered))

    records: list[dict[str, Any]] = []
    collected_at = datetime.now(timezone.utc).isoformat()

    for item in discovered[:max_pdfs]:
        pdf_url = item["pdf_url"]
        safe_name = re.sub(r'[<>:"/\\|?*]', "_", item["filename"])
        local_pdf = pdf_dir / safe_name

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

        extracted = _extract_fca_metrics(local_pdf)
        doc_type = _classify_doc_type(f"{safe_name} {extracted.get('text_preview', '')}")
        scope = _detect_scope(f"{safe_name} {extracted.get('text_preview', '')}")
        pub_date = _extract_date_from_filename(safe_name)

        record = {
            "filename": safe_name,
            "doc_type": doc_type,
            "region_scope": scope,
            "published_date": pub_date,
            "applicable_period": extracted.get("applicable_period"),
            "actual_fuel_cost_rs_kwh": extracted.get("actual_fuel_cost_rs_kwh"),
            "reference_fuel_cost_rs_kwh": extracted.get("reference_fuel_cost_rs_kwh"),
            "fca_rs_kwh": extracted.get("fca_rs_kwh"),
            "parse_status": extracted.get("parse_status"),
            "source_url": pdf_url,
            "sha256": sha256,
            "local_path": str(local_pdf),
            "collected_at": collected_at,
        }
        records.append(record)
        existing_manifest[pdf_url] = {
            "pdf_url": pdf_url,
            "filename": safe_name,
            "sha256": sha256,
            "local_path": str(local_pdf),
            "collected_at": collected_at,
        }

    manifest_file.write_text(
        json.dumps(list(existing_manifest.values()), indent=2), encoding="utf-8"
    )

    df = pd.DataFrame(records)
    out_csv = processed_path / "nepra_tariffs_fca.csv"
    df.to_csv(out_csv, index=False)
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    df = collect_nepra_data(max_pdfs=15)
    print(f"Processed {len(df)} NEPRA documents.")
    if not df.empty:
        cols = [
            "doc_type",
            "region_scope",
            "published_date",
            "applicable_period",
            "fca_rs_kwh",
            "parse_status",
            "filename",
        ]
        print(df[cols].to_string(index=False))
