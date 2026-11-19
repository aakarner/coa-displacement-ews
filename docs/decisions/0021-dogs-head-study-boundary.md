# 0021 — Include Dog’s Head in the fixed study geography

Austin annexed Dog’s Head for full purposes on June 1, 2026. The analysis uses
the union of the April 29 study boundary and the four City polygons for case
`C7a-2026-0003`. This selects the footprint in the development agreement.
The ordinance identifies approximately 2,614 acres. [Annexation ordinance,
Exhibits A and B](https://services.austintexas.gov/edims/document.cfm?id=475348).

The committed `config/geography/dogs_head.geojson` contains the four features
from the September 4 annexation-history extract pinned in
`config/demolition_jurisdiction_sources.csv`. To reproduce the selection, filter
that extract on the case number above and ordinance `20260521-060`. The
`current_austin_jurisdiction_boundary` target reclassifies the footprint as
Austin FULL in a derived jurisdiction file and retains the April snapshot for
historical coverage QA. [City annexation GIS layer](https://maps.austintexas.gov/arcgis/rest/services/Shared/BoundariesGrids_3/MapServer/5).

The grid gains 81 permanent H3 resolution-9 IDs. It covers the complete
annexation polygon, including its disconnected pieces. Of 88 cell centers
inside the footprint, one was already inside the April boundary and 87 enter
the study area. The computational grid now has 8,031 cells, of which 6,283
meet the City-center rule.

Parts 1, 2 and 3 use the same expanded fixed study area. Both comparison
vintages retain their original observation cutoffs. In particular, historical
311 and demolition coverage still follows the dated jurisdiction records.
All 87 newly included centers were in the City’s extraterritorial jurisdiction
through both baseline windows. The demolition and selected City 311 series
lack coverage there. The Travis court filing source covers those centers at
both cutoffs.
The April 2026 housing inventory assigns zero units to the 88 cells centered
in the annexation. The 20-unit minimum uses observed housing. The public map outlines the
annexation and allows readers to inspect the eligibility of the underlying
cells.

The 2025 Williamson certified parcel supplement keeps its reviewed 7,027-cell
source footprint. Re-selecting that source on the expanded grid brought in
2,194 additional Williamson accounts, including accounts already added through
property reviews. The existing 443 supplemental accounts plus the reviewed
overrides feed the expanded aggregation grid. Travis parcel records continue
through the ordinary unit hierarchy.

The historical Williamson address lookup uses the published September 4
snapshot. The pipeline checks the source and QA checksums and verifies every
referenced cell against the current grid and county crosswalk. Exact City,
grid and court screening still runs for the expanded geography.

Two previously excluded Travis filings have usable geocodes inside the annexed
area. The annual outcome panel admits both, and one falls within the shorter
paired filing history. An independent check places each source point inside
the ordinance footprint, outside the April boundary and in its assigned hex.

Across Austin, the same 2,693 cells qualify for Part 1 and the same 2,515
qualify for Part 2 as in the previously published analysis. After refitting
and matching the seven profiles, 2,687 baseline cells retain their profile
and six change. The expanded grid slightly changes ACS vulnerability and
amenity index values among eligible cells. For the paired analysis, all 2,515
retain their 2025 profile. One cell changes its 2026 assignment under the
fixed 2025 model.
