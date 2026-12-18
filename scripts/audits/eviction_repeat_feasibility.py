"""Pilot repeat filing linkage on local court records. Writes only aggregate results."""
import csv
import re
import unicodedata
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from datetime import date
from itertools import groupby
from pathlib import Path

OUT = Path("output")
DEST = OUT / "eviction_repeat_feasibility"
SOURCES = {
    "Travis": OUT / "eviction_filings_prepared_for_geocoding.csv",
    "Williamson": OUT / "williamson_eviction_filings_prepared_for_geocoding.csv",
}
UNIT = re.compile(r"(?:\b(?:UNIT|APT|APARTMENT|STE|SUITE)\.?\s*#?\s*|#\s*)([A-Z0-9]+(?:[-/][A-Z0-9]+)*)\b")
NONPERSON = re.compile(r"\b(?:OCCUPANTS?|TENANTS?|UNKNOWN|REDACTED|DECEASED|ESTATE|LLC|INC|CORPORATION|OCCUPIERS?|RESIDENTS?|SQUATTERS?|DBA|ET AL|CONFIDENTIAL|DOE)\b")
STREET = {"STREET":"ST", "DRIVE":"DR", "ROAD":"RD", "LANE":"LN", "AVENUE":"AVE",
          "BOULEVARD":"BLVD", "PARKWAY":"PKWY", "COURT":"CT", "CIRCLE":"CIR"}
RECENT = "Repeat in 365 days"
NO_PRIOR = "Linkable, no prior exact match in 365 days"
UNKNOWN = "Insufficient or ambiguous identifiers"


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def write_summary(name, rows):
    with (DEST / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def normalized(value):
    return "".join(c for c in unicodedata.normalize("NFKD", value.upper()) if not unicodedata.combining(c))


def person_key(raw):
    value = normalized(raw)
    # Discard generic parties; remove a trailing "and all other occupants" on a named row.
    value = re.sub(r"(?:\s*(?:AND|&|,)\s*)+(?:ALL\s+)?(?:OTHER\s+)?(?:OCCUPANTS?|TENANTS?)\b.*$", "", value)
    if NONPERSON.search(value) or re.search(r"\bAND\b|[&;/]|\d", value):
        return ""
    words = re.findall(r"[A-Z]+", value)
    if sum(len(w) > 1 and w not in {"JR", "SR", "II", "III", "IV"} for w in words) < 2:
        return ""
    return " ".join(words)


def dwelling_key(row):
    if row["geocoding_candidate"].upper() != "TRUE":
        return ""
    value = normalized(row["address_for_geocoding"])
    if not re.match(r"^\s*\d+\s", value) or re.search(r"\bP\W*O\W+BOX\b", value):
        return ""
    hits = list(UNIT.finditer(value))
    # Require an explicit, numbered unit. Never match two tenants on the building alone.
    if len(hits) != 1 or not any(c.isdigit() for c in hits[0][1]):
        return ""
    unit = hits[0]
    location = value[:unit.start()] + " " + value[unit.end():]
    location = re.sub(r"\b(\d{5})-\d{4}\b", r"\1", location)
    words = re.findall(r"[A-Z0-9]+", location)
    return " ".join(STREET.get(w,w) for w in words) + " UNIT " + unit[1]


@dataclass
class Case:
    county: str
    jp: str
    dates: set = field(default_factory=set)
    keys: set = field(default_factory=set)
    units: set = field(default_factory=set)
    statuses: set = field(default_factory=set)
    plaintiffs: set = field(default_factory=set)
    repeat_plaintiff_comparable: bool = False
    repeat_plaintiff_matches: bool = False
    gap: int | None = None
    same_day: bool = False

    def repeat_group(self):
        if self.gap is not None and self.gap <= 365:
            return RECENT
        return NO_PRIOR if self.keys and not self.same_day else UNKNOWN


def load_cases(include_party_details=True):
    cases = {}
    # The separate Travis party export covers JP3. Use its original plaintiff name.
    travis_jp3 = {r["case_number"].strip().upper(): r["plaintiff_name"]
                  for r in read_rows(OUT / "eviction_cases_clean.csv")} if include_party_details else {}
    for county, path in SOURCES.items():
        for row in read_rows(path):
            if row.get("case_uid", "present") in {"", "NA"} or row["file_date"] in {"", "NA"}:
                continue
            case_id = ":".join((county.upper(), row["jp_district"].upper(), row["case_number"].upper().strip()))
            case = cases.setdefault(case_id, Case(county, row["jp_district"]))
            case.dates.add(date.fromisoformat(row["file_date"]))
            if include_party_details:
                case.statuses.add(row["case_status"].strip())
                plaintiff = row.get("plaintiff_name", "")
                if county == "Travis" and case.jp == "JP3":
                    plaintiff = travis_jp3.get(row["case_number"].strip().upper(), "")
                if plaintiff.strip().upper() not in {"", "NA", "UNKNOWN", "REDACTED"}:
                    case.plaintiffs.add(" ".join(re.findall(r"[A-Z0-9]+", normalized(plaintiff))))
            dwelling, person = dwelling_key(row), person_key(row["defendant_name"])
            if dwelling:
                case.units.add(dwelling)
            if dwelling and person:
                case.keys.add((county, dwelling, person))
    for case in cases.values():
        if len(case.dates) != 1 or len(case.units) != 1:
            case.keys.clear()
    return cases


def find_repeats(cases):
    previous = defaultdict(deque)
    ordered = sorted((next(iter(c.dates)), uid) for uid,c in cases.items() if len(c.dates) == 1)
    for day, group in groupby(ordered, key=lambda item: item[0]):
        today = [cases[uid] for _, uid in group]
        counts = Counter(key for c in today for key in c.keys)
        for case in today:
            gaps = []
            for key in case.keys:
                history = previous[key]
                while history and (day - history[0][0]).days > 365:
                    history.popleft()
                if history:
                    gaps.append((day - history[-1][0]).days)
                for _, plaintiffs in history:
                    if case.plaintiffs and plaintiffs:
                        case.repeat_plaintiff_comparable = True
                        if case.plaintiffs & plaintiffs:
                            case.repeat_plaintiff_matches = True
            case.gap = min(gaps, default=None)
            case.same_day = any(counts[key] > 1 for key in case.keys)
        for case in today:
            for key in case.keys:
                previous[key].append((day, case.plaintiffs))


def outcome_group(case):
    if len(case.statuses) != 1:
        return "Other or conflicting status"
    status, = case.statuses
    if status == "Dismissed":
        return "Explicit dismissal"
    if status in {"Disposed", "Final Status", "Final Disposition", "Closed", "Closed - TEDP Confidential", "WOE Final Status"}:
        return "Generic closure"
    if status in {"Appealed", "Appealed to County", "Transferred", "Remanded from County - Civil"}:
        return "Appeal or transfer"
    if status in {"Judgment Satisfied", "Release of Judgment", "Judgment Released"}:
        return "Judgment activity, winner unspecified"
    if status == "Pending Writ Return":
        return "Pending writ return"
    return "Other or pending status"


def main():
    cases = load_cases()
    find_repeats(cases)
    current = {r["hex_id"]: r for r in read_rows(OUT / "part1/baseline_cluster_assignments.csv")}
    paired = {r["hex_id"] for r in read_rows(OUT / "part2/matrix/part2_eligibility_by_hex.csv")
              if r["common_comparison_ready"] == "TRUE"}
    summary, statuses, profiles = [], [], []
    for cutoff, sample, ids in [("2025-04-01","paired",paired), ("2026-04-01","paired",paired),
                                ("2026-04-01","current",set(current))]:
        path = OUT / "part2/evictions" / cutoff
        included = {}
        for r in read_rows(path / "eviction_case_window_membership.csv"):
            if r["event_window"] == "recent" and r["contributes_to_feature"] == "TRUE" and r["hex_id"] in ids:
                uid = r["case_number"]
                assert uid not in included and cases[uid].dates == {date.fromisoformat(r["file_date"])}
                included[uid] = r["hex_id"]
        expected = {r["hex_id"]: int(r["eviction_cases_latest_12mo"]) for r in read_rows(path / "eviction_features_by_hex.csv")
                    if r["hex_id"] in ids}
        totals = Counter(included.values())
        assert len(expected) == len(ids) and all(totals[h] == expected[h] for h in ids)
        by_court = defaultdict(list)
        status_counts = Counter()
        repeat_by_hex = Counter()
        for uid, h in included.items():
            case = cases[uid]
            by_court[case.county,case.jp].append(case)
            by_court["All","All"].append(case)
            status_counts[case.county,case.jp,case.repeat_group(),outcome_group(case)] += 1
            if case.repeat_group() == RECENT:
                repeat_by_hex[h] += 1
        for (county,jp), items in sorted(by_court.items()):
            counts = Counter(c.repeat_group() for c in items)
            row = dict(cutoff=cutoff, sample=sample, county=county, court=jp, filings=len(items),
                       repeat_180=sum(c.gap is not None and c.gap <= 180 for c in items),
                       repeat_365=counts[RECENT], no_prior_exact_match=counts[NO_PRIOR], uncertain=counts[UNKNOWN],
                       repeat_with_comparable_plaintiff=sum(c.repeat_plaintiff_comparable for c in items),
                       repeat_with_same_plaintiff=sum(c.repeat_plaintiff_matches for c in items),
                       dismissed=sum(outcome_group(c) == "Explicit dismissal" for c in items),
                       generic_closure=sum(outcome_group(c) == "Generic closure" for c in items))
            assert row["filings"] == row["repeat_365"] + row["no_prior_exact_match"] + row["uncertain"]
            summary.append(row)
        statuses.extend(dict(cutoff=cutoff,sample=sample,county=c,court=j,repeat_group=r,export_status_group=s,filings=n)
                        for (c,j,r,s),n in sorted(status_counts.items()))
        if sample == "current":
            for profile in sorted({r["tentative_name"] for r in current.values()}):
                hexes = [h for h in ids if current[h]["tentative_name"] == profile]
                def mean_rate(count):
                    return sum(100 * count[h] / float(current[h]["residential_units"]) for h in hexes) / len(hexes)
                profiles.append(dict(profile=profile,hexes=len(hexes),filings=sum(totals[h] for h in hexes),
                                     repeats=sum(repeat_by_hex[h] for h in hexes),mean_filing_rate=mean_rate(totals),
                                     mean_rate_excluding_detected_repeats=mean_rate(totals)-mean_rate(repeat_by_hex)))
    DEST.mkdir(exist_ok=True)
    write_summary("filing_linkage_by_court.csv", summary)
    write_summary("filing_status_by_repeat_group.csv", statuses)
    write_summary("current_profile_sensitivity.csv", profiles)


if __name__ == "__main__":
    main()
