"""Cache the public Austin records used in the CC folder analysis (2016-10 to 2026-10)."""
import csv
import io
from datetime import date
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

CACHE = Path("data/raw_311")
START, END = date(2016, 10, 1), date(2026, 10, 9)
with open("config/311_smoke_signal_types.csv") as config:
    types = ", ".join("'" + row["sr_type_desc"] + "'" for row in csv.DictReader(config))

def download(dataset, fields, timestamp, order, extra, filename):
    dest = CACHE / filename
    CACHE.mkdir(parents=True, exist_ok=True)
    with dest.with_suffix(".partial").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(fields.split(","))
        for year in range(START.year, END.year + 1):
            start = max(START, date(year, 1, 1))
            end = min(END, date(year + 1, 1, 1))
            offset = 0
            while True:
                query = urlencode({"$select": fields, "$where": f"{timestamp} >= '{start}' AND {timestamp} < '{end}'" + extra,
                                   "$order": order, "$limit": 50000, "$offset": offset})
                with urlopen(f"https://data.austintexas.gov/resource/{dataset}.csv?{query}", timeout=120) as response:
                    rows = list(csv.reader(io.TextIOWrapper(response, encoding="utf-8-sig")))
                if rows[0] != fields.split(","):
                    raise ValueError(f"Unexpected columns for {dataset}")
                writer.writerows(rows[1:])
                if len(rows) <= 50000:
                    break
                offset += 50000
    dest.with_suffix(".partial").replace(dest)

download("6wtj-zbtb", "case_id,address,opened_date,description,servicerequestnumber", "opened_date", "case_id", "", "cc_folder_portal_cases.csv")
download("xwdj-i9he", "sr_number,sr_created_date,sr_location,sr_type_desc,sr_location_lat,sr_location_long",
         "sr_created_date", "sr_number", f" AND sr_type_desc IN ({types})", "cc_folder_code_requests.csv")
