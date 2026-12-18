"""Recreate dated owner rows for EWS properties using the production county adapters."""
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/data"))
import build_other_county_ownership as county

cache = ROOT / "data/raw_parcels/ownership_research/landlord_mapper"
cache.mkdir(parents=True, exist_ok=True)
lm_root = ROOT.parent / "landlord-mapper"
lm = county.load_classifier(lm_root / "historical_ownership.py")
args = SimpleNamespace(root=ROOT, output_dir=ROOT / "output/part2/ownership")
args.target = args.output_dir / "ownership_target_parcels.csv"
targets = county.read_target(args.target)
config = json.loads((ROOT / "config/williamson_ownership_sources.json").read_text())
reviews = county.read_reference_reviews()
fields = ["parcel_id", "owner_id", "owner_name", "owner_address", "owner_zip", "situs_address"]


def extract(row):
    confidential = lm.parse_optional_bool(row.get("owner_confidential_flag")) is True
    if confidential:
        return
    name = lm.clean_text(row.get("owner_name"))
    if not name or county.SUPPRESSED_RE.search(name):
        return
    mail_hidden = lm.parse_optional_bool(row.get("owner_address_suppressed_flag")) is True
    return [row["parcel_id"], row.get("owner_id", ""), name,
            "" if mail_hidden else lm.source_owner_address(row),
            "" if mail_hidden else lm.zip5(row.get("owner_addr_zip")),
            lm.source_situs_address(row)]


def write_rows(writer, rows):
    for row in rows:
        values = extract(row)
        if values:
            writer.writerow(values)


for year in (2024, 2025):
    dest = cache / f"appraisal_rows_{year}.csv"
    tmp = dest.with_suffix(".partial")
    with tmp.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        travis = lm_root / f"data/historical_ownership/{year}/intermediate/travis_{year}_owner_rows.csv"
        with travis.open(newline="") as source:
            write_rows(writer, csv.DictReader(source))
        hays, _ = county.parse_hays(ROOT / f"data/raw_parcels/appraisal_history/hays/{year}/hays_{year}.zip",
                                    year, targets, lm)
        for rows in hays.values():
            write_rows(writer, rows)
        source = config[f"certified_{year}"]
        cert_path = ROOT / source["path"]
        assert county.digest(cert_path) == source["sha256"]
        cert, _ = county.parse_williamson_report(cert_path, year, targets)
        gis, _ = county.verified_gis(args, config[f"gis_{year}"], lm, year=year)
        for pid in sorted(set(cert) | set(gis)):
            cert_rows, gis_rows = cert.get(pid, []), gis.get(pid, [])
            rows, _ = county.reconciliation.reconcile_year(cert_rows, gis_rows, lm, year=year)
            if (year, pid) in reviews:
                rows = county.apply_reference_review(cert_rows, gis_rows, reviews[year, pid], year, pid)
            write_rows(writer, rows)
    tmp.replace(dest)
    print(year, dest, flush=True)
