"""Aggregate filing linkage by hex for reporting and cluster sensitivity analysis."""
import argparse
import csv
from collections import Counter
from datetime import date
from pathlib import Path
from tempfile import NamedTemporaryFile

from eviction_repeat_feasibility import (
    NO_PRIOR, RECENT, UNKNOWN, find_repeats, load_cases, read_rows,
)

ROOT = Path("output")
DEST = ROOT / "eviction_repeat_clusters"
GROUPS = {NO_PRIOR: "no_prior_match", RECENT: "detected_repeat", UNKNOWN: "ambiguous"}
WINDOWS = {"recent": "eviction_cases_latest_12mo", "previous": "eviction_cases_previous_12mo"}


def window_counts(cases, cutoff):
    source = ROOT / "part2/evictions" / cutoff
    counts = Counter()
    seen = set()
    for row in read_rows(source / "eviction_case_window_membership.csv"):
        window = row["event_window"]
        if window not in WINDOWS or row["contributes_to_feature"] != "TRUE":
            continue
        uid = row["case_number"]
        assert uid not in seen and cases[uid].dates == {date.fromisoformat(row["file_date"])}
        seen.add(uid)
        counts[row["hex_id"], window, GROUPS[cases[uid].repeat_group()]] += 1
    reconciled = 0
    for row in read_rows(source / "eviction_features_by_hex.csv"):
        key = row["hex_id"]
        result = {"cutoff": cutoff, "hex_id": key}
        for window, field in WINDOWS.items():
            observed = row["eviction_count_observed"] == "TRUE"
            values = {group: counts[key, window, group] for group in GROUPS.values()}
            total = sum(values.values())
            assert (observed and total == int(row[field])) or (
                not observed and row[field] in {"", "NA"} and total == 0
            )
            reconciled += total
            result.update({f"{window}_{group}": n if observed else None for group, n in values.items()})
        yield result
    assert reconciled == len(seen)


def reporting_row(row):
    repeat = row["recent_detected_repeat"]
    ambiguous = row["recent_ambiguous"]
    total = None if repeat is None else repeat + ambiguous + row["recent_no_prior_match"]
    return {
        "cutoff": row["cutoff"], "hex_id": row["hex_id"],
        "eviction_cases_latest_12mo": total,
        "eviction_detected_repeat_cases_latest_12mo": repeat,
        "eviction_ambiguous_cases_latest_12mo": ambiguous,
        "eviction_detected_repeat_share_latest_12mo": repeat / total if total else None,
        "eviction_ambiguous_share_latest_12mo": ambiguous / total if total else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reporting", action="store_true", help="Write current and paired map/output context")
    args = parser.parse_args()
    cases = load_cases(include_party_details=False)
    find_repeats(cases)
    rows = [row for cutoff in ("2025-04-01", "2026-04-01") for row in window_counts(cases, cutoff)]
    if args.reporting:
        rows = [reporting_row(row) for row in rows]
        path = ROOT / "eviction_filing_context" / "filing_shares_by_hex.csv"
    else:
        path = DEST / "filing_counts_by_hex.csv"
    path.parent.mkdir(exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, newline="", delete=False) as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    Path(out.name).replace(path)


if __name__ == "__main__":
    main()
