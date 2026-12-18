"""Estimate dwelling units in the selected BP scope. Preserve each published permit ID.
Run from the repository root before compare_demolition_unit_weights.R.
"""
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

ROOT = Path("output/demolition_unit_sensitivity")
ROOT.mkdir(parents=True, exist_ok=True)
SOURCE = Path("output/part2/demolitions/demolition_event_locations.csv")


def number(value):
    clean = value.replace(",", "").strip()
    return int(clean) if clean.isdigit() else None


def address_key(address):
    address = address.upper().replace("25TH HALF", "25 1/2")
    return re.sub(r"\s+", " ", address).strip()


def target(row):
    # Boilerplate, replacement buildings and units receiving a relocated structure
    # are outside the demolition scope.
    s = re.split(r"\*{2,}|the building shall not|to (?:construct|build|make way for)|to be replaced (?:by|with)",
                 row["Description"].lower(), maxsplit=1)[0]
    return re.sub(r"\s+", " ", s).strip()


def building_area(row):
    area = number(row["Total Existing Bldg SQFT"])
    if area:
        return area
    found = re.findall(r"\b(\d[\d,]{2,})\s*(?:sq\.?\s*f|s\.?f\b|square\s*f)", target(row))
    return number(found[0]) if len(found) == 1 else None


# Scope-sensitive overrides. IDs are from the 2026-04-01 extract.
# Each pair of Lamar Square permits identifies a separate building, address and parcel.
reviews = {
    "2021-124914 BP": (1, "shared scope allocation", "One house here; the duplex is on sibling BP 2021-124915.", "Master 12727992"),
    "2022-150607 BP": (0, "shared scope allocation", "Carport-only sibling per final BP annotation. Duplex is counted on BP 2022-150465.", "Master 13017589"),
    "2023-127055 BP": (0, "shared scope allocation", "Garage-only sibling. The duplex is counted on BP 2023-127051.", "Master 13205945"),
    "2024-045054 BP": (0, "unfinished dwelling assumption", "Explicitly unfinished ADU. Assume no existing habitable housing unit.", "BP description"),
    "2025-160284 BP": (60, "housing authority demolition footprint", "HACA existing-site inventory: 97 existing, 37 in original buildings. HLC restores the 11 original buildings and removes the other 16.",
                       "https://services.austintexas.gov/edims/document.cfm?id=465593#page=4 | https://services.austintexas.gov/edims/document.cfm?id=461804"),
    "2025-001511 BP": (26, "whole-site inventory estimate", "One scope for three apartment structures. Pre-demolition broker offering for 1202 E 51st reports 26 units.",
                       "https://www.loopnet.com/Listing/1202-E-51st-St-Austin-TX/10982383/"),
    "2025-152856 BP": (6, "city-verified building", "City inspection identifies six units at 1209 E 52nd. Also appears in Austin affordable housing inventory ahi:4477.",
                       "https://austintx.new.swagit.com/videos/346801"),
    "2024-123457 BP": (0, "reviewed nonhousing scope", "Class 648 but the City zoning record identifies offices and commercial businesses. The City later ordered commercial demolition.",
                       "https://services.austintexas.gov/edims/document.cfm?id=335624 | https://services.austintexas.gov/edims/document.cfm?id=427285"),
    "2023-053099 BP": (74, "city-verified project", "The City identifies 74 apartments removed at Town Lake Village, matching the BP.",
                       "https://services.austintexas.gov/edims/document.cfm?id=452127"),
}
# These exact-address CoStar matches apply to a whole building or property explicitly
# covered by this BP. A partial-building or phase permit never inherits the site total.
inventory_permits = {
    "2024-039915 BP": 12, "2024-039927 BP": 12, "2025-046160 BP": 15,
    "2025-157600 BP": 16, "2023-119957 BP": 252,
    "2023-073032 BP": 14, "2023-073038 BP": 16,
}
# Five sibling BPs repeat the same mixed-use scope (two apartment buildings).
# The two William Holland addresses account for those buildings.
for pid in ("2023-073022 BP", "2023-073025 BP", "2023-073027 BP"):
    reviews[pid] = (0, "shared scope allocation", "Two multifamily buildings allocated to the two exact William Holland apartment inventory matches. Other sibling BPs receive zero allocated units.", "Master permit 13149457; local CoStar 2023 Q1")
# These historical parents repeat the project count on sibling permits. Equal shares
# conserve the project estimate when the individual building counts are unknown.
project_estimates = {"10884261": 30, "11149899": 108, "11420328": 116,
                     "11997157": 17, "12102909": 57, "12153016": 42, "12318747": 2, "12665088": 2}

words = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
         "seven": 7, "eight": 8, "nine": 9, "ten": 10, "twelve": 12}
quant = r"(\d{1,3}|" + "|".join(words) + ")"
plex = r"\b(duplex|tri[ -]?plex|(?:four|4|quad(?:ra)?)[ -]?plex)\b"
sf = r"\b(?:s[ .-]?f[ .-]?r|single[ -]family(?: residence| home| house)?|residence|house|home)\b"
anc_dwelling = r"\b(?:garage[ /-]+(?:apartment|apt)|adu|accessory dwelling unit|guest[ -]?house)\b"
multi = r"apartment|multi[ -]?family|condominium|multi[ -]?unit|family bldg"


def estimate(r, prior, parent_sizes):
    s = target(r)
    raw = number(r["Housing Units"])
    detail = r["Permit Class"][3:6]
    parent = r["Master Permit Num"]
    if r["permit_id"] in reviews:
        return reviews[r["permit_id"]]
    if r["permit_id"] in inventory_permits:
        assert prior and int(float(prior["units"])) == inventory_permits[r["permit_id"]]
        return (int(float(prior["units"])), "matched property inventory estimate",
                "Exact pre-issue apartment address with matching demolition scope.", f"CoStar {prior['quarter']} | {prior['address']} | {prior['property_names']}")
    if parent in project_estimates:
        return (project_estimates[parent] / parent_sizes[parent], "shared project estimate",
                "Apparent project count divided among sibling building permits. Per-building allocation is uncertain.", "Master " + parent)
    if re.search(r"nursing home|convalescent|nursing facility", s):
        return (0, "institutional use assumption", "Self-contained housing units unknown. Assume zero independent units and exclude beds.", "BP description")
    if re.search(r"(one|1|half) (side|half|unit) (of|in) (a |the )?(duplex|fourplex|apartment)", s):
        return (1, "single-unit scope", "Only one unit/side in the described building.", "BP description")
    match = re.search(r"\b" + quant + r"[ -]+(?:dwelling |residential |apartment |housing )?units?\b", s)
    if match:
        n = words.get(match[1]) or int(match[1])
        if n and not re.search(r"\b(bldg|building|apt|address|suite)\s*$", s[:match.start()]):
            return n, "scope count", "Unit count in the demolition description.", "BP description"
    m = re.search(plex, s)
    if m:
        n = 2 if "duplex" == m[1] else 3 if m[1].startswith("tri") else 4
        # Some scopes explicitly include another home as a separate target.
        if re.search(sf + r"[^.]{0,65}(?:and|total demo of) (?:a |an )?" + plex, s):
            n += 1
        return n, "scope type", "Count inferred from the named dwelling type(s).", "BP description"
    if re.search(sf, s) and re.search(anc_dwelling, s) and re.search(r"\b(and|with)\b|\s&\s", s):
        return 2, "scope type", "Main dwelling plus an explicitly named secondary dwelling.", "BP description"
    if detail == "645" and (not raw or raw != 1) and re.search(sf, s) and not re.search(multi + r"|\b(?:two|2|three|3|multiple) (?:homes|houses|sfrs?)\b", s):
        return 1, "scope type", "Single home in the description and one-family class.", "BP description and class"
    if re.search(sf, s) and not re.search(multi + r"|duplex|fourplex|triplex", s) and not raw:
        return 1, "scope type", "Description identifies a home.", "BP description"
    if not raw and detail in ("645", "646", "647", "648"):
        n = {"645": 1, "646": 2, "647": 3, "648": 5}[detail]
        return n, "class proxy", "Missing/zero field. Use lower end of the detailed dwelling class.", "BP detailed class"
    if raw:
        uncertain = ((detail in ("647", "648") and raw < int({"647":3,"648":5}[detail])) or
                     (raw == 1 and re.search(multi,s) and not re.search(anc_dwelling,s)) or
                     (detail == "646" and raw == 1) or (parent_sizes[parent] > 1 and detail in ("647","648","649")))
        return raw, "reported scope uncertain" if uncertain else "reported", "Positive Housing Units field.", "BP Housing Units"
    return 1, "unknown proxy", "Zero/missing units and ambiguous structure. Use one event-equivalent.", "BP"


def main():
    with SOURCE.open() as f:
        events = list(csv.DictReader(f))
    assert len({r["permit_id"] for r in events}) == len(events)
    parent_sizes = Counter(r["Master Permit Num"] for r in events if r["Master Permit Num"] not in ("", "NA"))
    history = defaultdict(list)
    with open("output/costar_context/property_quarters.csv") as f:
        for q in csv.DictReader(f):
            if q["units"] not in ("", "NA", "0") and q["conflicting_records"] == "FALSE":
                history[address_key(q["address"])].append(q)
    # Estimate gross area per unit with older, single-permit multifamily records.
    # Exclude mixed-use, shared parents, group quarters and ambiguous scopes.
    ratios = []
    for r in events:
        n, area = number(r["Housing Units"]), building_area(r)
        if (r["issue_date"] < "2021-04-02" and r["Permit Class"].startswith("C-")
                and n and n >= 3 and area and parent_sizes[r["Master Permit Num"]] <= 1
                and not re.search(r"mixed|nursing|warehouse|retail|garage|office", target(r))):
            ratios.append(area / n)
    typical = median(ratios)
    rows = []
    for r in events:
        candidates = [q for q in history[address_key(r["Original Address 1"])] if q["quarter_end"] < r["issue_date"]]
        latest = max(candidates, key=lambda q: q["quarter_end"]) if candidates else None
        if latest and len({q["property_key"] for q in candidates if q["quarter_end"] == latest["quarter_end"]}) != 1:
            latest = None
        best, method, note, source = estimate(r, latest, parent_sizes)
        raw, area, desc = number(r["Housing Units"]), building_area(r), target(r)
        alternative = best
        # Test whether unresolved single-building apartment scopes could hide larger
        # losses; never inflate a mixed-use project, a group facility or shared area.
        if (method in ("reported scope uncertain","class proxy","unknown proxy") and area
                and r["Permit Class"].startswith("C-") and parent_sizes[r["Master Permit Num"]] <= 1
                and re.search(multi, desc) and not re.search(r"mixed|leasing|store|commercial|office|pool|garage|maintenance", desc)):
            alternative = max(best, round(area / typical))
        if r["permit_id"] == "2024-126868 BP":
            # Both scopes show 6,129 square feet. Test the sister building's
            # six units in place of one, without applying the site's entire inventory.
            alternative = 6
        rows.append(dict(permit_id=r["permit_id"], issue_date=r["issue_date"], hex_id=r["hex_id"],
            spatial_status=r["spatial_status"], total_demo_flag=r["is_total_demolition"],
            address=r["Original Address 1"], permit_class=r["Permit Class"], master_permit=r["Master Permit Num"],
            description=r["Description"], existing_sqft=area, reported_units=raw,
            field_weight=raw if raw else 1, reviewed_weight=best, area_test_weight=alternative,
            method=method, evidence=note, source=source, preissue_inventory_units=latest["units"] if latest else None,
            inventory_quarter=latest["quarter"] if latest else None))
    for name, records in [("permit_unit_estimates", rows), ("area_donors_summary", [dict(
            cutoff="2021-04-02", donor_permits=len(ratios), median_gross_sqft_per_reported_unit=typical)])]:
        with (ROOT / (name + ".csv")).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)
    print(len(rows), "permits;", len(ratios), "area donors;", round(typical,1), "sqft/unit")


if __name__ == "__main__":
    main()
