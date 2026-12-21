"""Pakistan's annual battery imports from the UN Comtrade public preview API (no key).

Coverage:
- HS 8506.50 lithium primary cells/batteries
- HS 8507.10 lead-acid engine-starting batteries
- HS 8507.20 other lead-acid batteries
- HS 8507.60 lithium-ion accumulators
- years 2015-2025, imports (flowCode M), partner = World (0)

The first six columns keep the original exploratory schema. The remaining
columns preserve Comtrade's quality/estimation flags so downstream users can
see whether a number is reported or estimated. Raw JSON is cached in
data/raw with a manifest row, so re-runs do not call the API again.
"""
import time

from .common import RAW, get_raw, manifest_info, write_csv

URL = "https://comtradeapi.un.org/public/v1/preview/C/A/HS"
CODES = {
    "850650": "lithium (primary cells)",
    "850710": "lead-acid, engine starting",
    "850720": "lead-acid, other",
    "850760": "lithium-ion",
}
YEARS = range(2015, 2026)

FIELDS = [
    # legacy schema (kept first for backward compatibility)
    "year", "hs_code", "product", "import_value_usd", "net_weight_kg", "quantity",
    # API quality / estimation flags
    "is_qty_estimated", "alt_qty", "alt_qty_unit_code", "is_alt_qty_estimated",
    "is_net_weight_estimated", "gross_weight_kg", "is_gross_weight_estimated",
    "cif_value_usd", "fob_value_usd", "legacy_estimation_flag", "is_reported",
    "is_aggregate", "qty_unit_code",
]


def main():
    rows = []
    for code, label in CODES.items():
        for year in YEARS:  # the preview allows one code and one period per call
            name = f"comtrade_{code}_{year}.json"
            cached = (RAW / name).exists() and bool(manifest_info(name))
            params = {
                "reporterCode": 586, "period": year, "cmdCode": code,
                "flowCode": "M", "partnerCode": 0, "partner2Code": 0,
                "motCode": 0, "customsCode": "C00",
            }
            r, _ = get_raw(name, URL, params=params)
            if not cached:
                time.sleep(2)  # be polite to the free preview API between calls
            data = r.json().get("data") or []
            if not data:
                print("no data:", code, year)
            for d in data:
                rows.append({
                    "year": year, "hs_code": code, "product": label,
                    "import_value_usd": d.get("primaryValue"),
                    "net_weight_kg": d.get("netWgt"),
                    "quantity": d.get("qty"),
                    "is_qty_estimated": d.get("isQtyEstimated"),
                    "alt_qty": d.get("altQty"),
                    "alt_qty_unit_code": d.get("altQtyUnitCode"),
                    "is_alt_qty_estimated": d.get("isAltQtyEstimated"),
                    "is_net_weight_estimated": d.get("isNetWgtEstimated"),
                    "gross_weight_kg": d.get("grossWgt"),
                    "is_gross_weight_estimated": d.get("isGrossWgtEstimated"),
                    "cif_value_usd": d.get("cifvalue"),
                    "fob_value_usd": d.get("fobvalue"),
                    "legacy_estimation_flag": d.get("legacyEstimationFlag"),
                    "is_reported": d.get("isReported"),
                    "is_aggregate": d.get("isAggregate"),
                    "qty_unit_code": d.get("qtyUnitCode"),
                })
    write_csv("battery_imports.csv", rows, fieldnames=FIELDS)


if __name__ == "__main__":
    main()
