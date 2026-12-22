"""Collect and normalize real PAMA vehicle production & sales (2021-07 to 2026-11).

Sources (official Pakistan Automotive Manufacturers Association - pama.org.pk):
  1. https://pama.org.pk/wp-content/uploads/2026/08/five-years-12.xlsx
     Sheets '2021-22' .. '2025-26' -> monthly 2021-07..2026-06
  2. https://pama.org.pk/wp-content/uploads/2026/12/Production-Sales-November-2026.pdf
     Monthly 2026-07..2026-11 (plus 2025-07..2025-11 cross-checked against Excel)

Outputs:
  - battery_data_collectors/data/external/pama_monthly_production_sales.csv
    (long format: year_month, category, production_units, sales_units, source_file, source_url, is_synthetic)

Run from project root:
    python scripts/collect_pama_real.py
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import pdfplumber
import requests

EXCEL_URL = "https://pama.org.pk/wp-content/uploads/2026/08/five-years-12.xlsx"
PDF_URL = "https://pama.org.pk/wp-content/uploads/2026/12/Production-Sales-November-2026.pdf"

TARGET_SHEETS = ["2021-22", "2022-23", "2023-24", "2024-25", "2025-26"]

# Canonical category names -> matching label substrings in Excel/PDF
CATEGORIES = {
    "passenger_cars": "TOTAL CARS",
    "jeeps_pickups": "TOTAL JEEPS & PICK-UPS",
    "trucks": "TOTAL TRUCKS",
    "buses": "TOTAL BUSES",
    "farm_tractors": "TOTAL TRACTORS",
    "two_three_wheelers": "TOTAL 2/3 WHEELERS",
}

MONTH_MAP = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6, "june": 6,
    "jul": 7, "july": 7, "aug": 8, "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12,
}


def download_if_missing(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return
    resp = requests.get(url, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
    resp.raise_for_status()
    dest.write_bytes(resp.content)


def norm_label(text: str) -> str:
    return re.sub(r"\s+", " ", text.upper().replace("-", "-")).strip()


def parse_month_header(cell: object) -> str | None:
    if not isinstance(cell, str):
        return None
    m = re.match(r"^\s*([A-Za-z]+)\s*'\s*(\d{2})\s*$", cell.strip())
    if not m:
        return None
    mon = MONTH_MAP.get(m.group(1).lower())
    if not mon:
        return None
    year = 2000 + int(m.group(2))
    return f"{year:04d}-{mon:02d}"


def clean_num(val: object) -> int:
    if pd.isna(val):
        return 0
    s = str(val).replace(",", "").replace(" ", "").strip()
    if s in ("", "-", "–", "nan", "None"):
        return 0
    return int(round(float(s)))


def parse_excel_sheets(xlsx_path: Path) -> pd.DataFrame:
    xl = pd.ExcelFile(xlsx_path)
    records: dict[tuple[str, str], dict[str, int]] = {}

    for sheet in TARGET_SHEETS:
        df = pd.read_excel(xl, sheet_name=sheet, header=None)

        # Find the header row containing month labels like July'25 .. June'26
        month_cols: dict[int, str] = {}
        for idx in range(min(15, len(df))):
            found = {}
            for col_i in range(df.shape[1]):
                ym = parse_month_header(df.iat[idx, col_i])
                if ym:
                    found[col_i] = ym
            if len(found) == 12:
                month_cols = found
                break
        if len(month_cols) != 12:
            raise ValueError(f"Could not find 12 month headers in sheet {sheet}")

        # Scan for TOTAL rows (each total has Prod row and next row Sale)
        for idx in range(len(df)):
            left_text = norm_label(" ".join(
                str(df.iat[idx, c]) for c in range(min(4, df.shape[1])) if pd.notna(df.iat[idx, c])
            ))
            matched_cat = None
            for cat, target in CATEGORIES.items():
                if target in left_text and "TRUCKS & BUSES" not in left_text:
                    matched_cat = cat
                    break
            if not matched_cat:
                continue

            # Check Prod vs Sale in columns 0..4
            row_type_text = " ".join(
                str(df.iat[idx, c]) for c in range(min(5, df.shape[1])) if pd.notna(df.iat[idx, c])
            ).lower()
            is_prod = "prod" in row_type_text
            if not is_prod:
                continue

            sale_idx = idx + 1
            for col_i, ym in month_cols.items():
                prod_val = clean_num(df.iat[idx, col_i])
                sale_val = clean_num(df.iat[sale_idx, col_i]) if sale_idx < len(df) else 0
                records[(ym, matched_cat)] = {
                    "production_units": prod_val,
                    "sales_units": sale_val,
                }

    rows = []
    for (ym, cat), vals in sorted(records.items()):
        rows.append({
            "year_month": ym,
            "category": cat,
            "production_units": vals["production_units"],
            "sales_units": vals["sales_units"],
            "source_file": xlsx_path.name,
            "source_url": EXCEL_URL,
            "is_synthetic": False,
        })
    return pd.DataFrame(rows)


def parse_nov2026_pdf(pdf_path: Path) -> pd.DataFrame:
    """Parse July'25..Nov'25 and July'26..Nov'26 totals from Production-Sales-November-2026.pdf."""
    # Pages 1..4 correspond to categories in order
    page_targets = [
        (0, [("passenger_cars", "TOTAL", "CARS")]),
        (1, [("jeeps_pickups", "TOTAL JEEPS", "& PICK-UPs")]),
        (2, [("trucks", "TOTAL", "TRUCKS"), ("buses", "TOTAL", "BUSES"), ("farm_tractors", "TOTAL", "TRACTORS")]),
        (3, [("two_three_wheelers", "TOTAL 2/3", "Wheelers")]),
    ]

    records: dict[tuple[str, str], dict[str, int]] = {}
    with pdfplumber.open(pdf_path) as pdf:
        for page_idx, targets in page_targets:
            page = pdf.pages[page_idx]
            words = page.extract_words(x_tolerance=2, y_tolerance=3)

            # Locate unique header month x-centers (July'25..Nov'25 and July'26..Nov'26)
            header_map: dict[str, float] = {}
            for w in words:
                ym = parse_month_header(w["text"])
                if ym and ym not in header_map:
                    header_map[ym] = (w["x0"] + w["x1"]) / 2.0
            header_cols = sorted(((x, ym) for ym, x in header_map.items()), key=lambda x: x[0])
            if len(header_cols) != 10:
                raise ValueError(f"Page {page_idx+1}: expected 10 month headers, got {header_cols}")

            # Deduplicate Cumulative x-centers (~2 centers: mid-table and far-right)
            cum_xs_raw = sorted((w["x0"] + w["x1"]) / 2.0 for w in words if w["text"].lower().startswith("cumul"))
            cum_xs: list[float] = []
            for x in cum_xs_raw:
                if not cum_xs or abs(x - cum_xs[-1]) > 10:
                    cum_xs.append(x)
            all_col_centers = [(x, ym) for x, ym in header_cols] + [(x, "CUMUL") for x in cum_xs]
            all_col_centers.sort(key=lambda x: x[0])

            # Group words into visual lines (row spacing is ~12pt; cluster within 5pt)
            words_y = sorted(words, key=lambda w: w["top"])
            lines: list[list[dict]] = []
            for w in words_y:
                if not lines or (w["top"] - lines[-1][0]["top"]) > 5.0:
                    lines.append([w])
                else:
                    lines[-1].append(w)

            for cat, top_kw, bot_kw in targets:
                prod_line = None
                sale_line = None
                for i, cur_words in enumerate(lines):
                    line_txt = norm_label(" ".join(w["text"] for w in sorted(cur_words, key=lambda x: x["x0"])))
                    if top_kw.upper() in line_txt and "TRUCKS & BUSES" not in line_txt and "SUB-TOTAL" not in line_txt:
                        if i + 1 < len(lines):
                            next_words = lines[i + 1]
                            next_txt = norm_label(" ".join(w["text"] for w in sorted(next_words, key=lambda x: x["x0"])))
                            if "SALE" in next_txt and bot_kw.upper() in (line_txt + " " + next_txt):
                                prod_line, sale_line = cur_words, next_words
                                break
                if prod_line is None or sale_line is None:
                    raise ValueError(f"Could not find {cat} TOTAL on page {page_idx+1}")

                def extract_row_vals(row_words: list[dict]) -> dict[str, int]:
                    buckets: dict[str, list[str]] = {ym: [] for _, ym in header_cols}
                    first_col_x = all_col_centers[0][0]
                    for w in sorted(row_words, key=lambda x: x["x0"]):
                        xc = (w["x0"] + w["x1"]) / 2.0
                        if xc < first_col_x - 25:
                            continue
                        nearest_x, nearest_lbl = min(all_col_centers, key=lambda c: abs(c[0] - xc))
                        if nearest_lbl != "CUMUL":
                            buckets[nearest_lbl].append(w["text"])
                    return {ym: clean_num("".join(toks)) for ym, toks in buckets.items()}

                prods = extract_row_vals(prod_line)
                sales = extract_row_vals(sale_line)
                for ym in prods:
                    records[(ym, cat)] = {"production_units": prods[ym], "sales_units": sales[ym]}

    rows = []
    for (ym, cat), vals in sorted(records.items()):
        rows.append({
            "year_month": ym,
            "category": cat,
            "production_units": vals["production_units"],
            "sales_units": vals["sales_units"],
            "source_file": pdf_path.name,
            "source_url": PDF_URL,
            "is_synthetic": False,
        })
    return pd.DataFrame(rows)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    raw_dir = root / "battery_data_collectors" / "data" / "raw"
    ext_dir = root / "battery_data_collectors" / "data" / "external"
    ext_dir.mkdir(parents=True, exist_ok=True)

    xlsx_path = raw_dir / "pama_five_years.xlsx"
    pdf_path = raw_dir / "pama_nov_2026.pdf"
    download_if_missing(EXCEL_URL, xlsx_path)
    download_if_missing(PDF_URL, pdf_path)

    df_xlsx = parse_excel_sheets(xlsx_path)
    df_pdf = parse_nov2026_pdf(pdf_path)

    # Cross-check overlapping 2025-07..2025-11 months between PDF and Excel
    overlap_pdf = df_pdf[df_pdf["year_month"] <= "2025-11"].set_index(["year_month", "category"])
    overlap_xlsx = df_xlsx[df_xlsx["year_month"].isin(overlap_pdf.index.get_level_values(0))].set_index(["year_month", "category"])
    for idx in overlap_pdf.index:
        p_prod, p_sale = overlap_pdf.loc[idx, ["production_units", "sales_units"]]
        x_prod, x_sale = overlap_xlsx.loc[idx, ["production_units", "sales_units"]]
        if (p_prod, p_sale) != (x_prod, x_sale):
            raise AssertionError(f"Mismatch {idx}: PDF=({p_prod},{p_sale}) vs XLSX=({x_prod},{x_sale})")
    print(f"Verified {len(overlap_pdf)} overlapping (month, category) pairs between PDF and Excel: 100% EXACT MATCH.")

    # Combine Excel (2021-07..2026-06) + PDF (2026-07..2026-11)
    df_all = pd.concat([df_xlsx, df_pdf[df_pdf["year_month"] >= "2026-07"]], ignore_index=True)
    df_all = df_all.sort_values(["year_month", "category"]).reset_index(drop=True)

    out_path = ext_dir / "pama_monthly_production_sales.csv"
    df_all.to_csv(out_path, index=False)

    print(f"Saved {len(df_all):,} rows ({df_all['year_month'].min()} .. {df_all['year_month'].max()}) -> {out_path}")
    print("\nSummary by category (2022-01..2026-11):")
    sub = df_all[df_all["year_month"] >= "2022-01"]
    print(sub.groupby("category")[["production_units", "sales_units"]].agg(["count", "min", "mean", "max"]).round(0).to_string())


if __name__ == "__main__":
    main()
