"""Pakistan's annual battery imports from the UN Comtrade public preview API (no key)."""
import time

from .common import fetch, save_raw, write_csv

URL = "https://comtradeapi.un.org/public/v1/preview/C/A/HS"
CODES = {"850710": "lead-acid, engine starting", "850720": "lead-acid, other",
         "850760": "lithium-ion"}
YEARS = range(2019, 2026)


def main():
    rows = []
    for code, label in CODES.items():
        for year in YEARS:  # the preview allows one code and one period per call
            r = fetch(URL, {"reporterCode": 586, "period": year, "cmdCode": code,
                            "flowCode": "M", "partnerCode": 0, "partner2Code": 0,
                            "motCode": 0, "customsCode": "C00"})
            save_raw(f"comtrade_{code}_{year}.json", r)
            data = r.json().get("data") or []
            if not data:
                print("no data:", code, year)
            for d in data:
                rows.append({"year": year, "hs_code": code, "product": label,
                             "import_value_usd": d.get("primaryValue"),
                             "net_weight_kg": d.get("netWgt"), "quantity": d.get("qty")})
            time.sleep(2)
    write_csv("battery_imports.csv", rows)


if __name__ == "__main__":
    main()
