# Current Part 1 measurement

Part 1 reconstructs the April 1, 2026 snapshot on all eligible current cells.
It shares the corrected component formulas with Part 2, without importing the
paired eligibility mask. Source reconstructions currently live under
output/part2/ because that is where they were first assembled; their storage
location does not impose a two-date requirement on Part 1.

## Rules

- **Residential support:** recover omitted active Williamson accounts only with
  corroborated housing evidence. Reference-only tax accounts provide geometry
  for their active account and never add duplicate units. Counts still follow
  the observed/model hierarchy and final land-use review.
- **Rent:** choose BG if all three 2014/2019/2024 estimates are positive finite,
  have finite nonnegative MOEs, and MOE/estimate is at most 0.30. Otherwise use
  tract if all three pass. Otherwise all rent terms remain missing. Never mix
  geographic levels within a history. Compute level, annualized real log
  growth and growth acceleration in 2024 dollars. Part 2 adds the analogous
  2013/2018/2023 requirements and fixes source level across all six vintages.
- **Vulnerability:** require all five existing components—low income, renters,
  poverty, rent burden and low educational attainment—from the 2024 ACS.
  Missing allocated counts are not zero. Income MOE is a diagnostic, not an
  additional eligibility screen in this specification.
- **Ownership.** The smoke signal is the percentage of observed homes held in
  presumed-private portfolios with at least 50 estimated units across the fixed
  Austin EWS footprint in Travis, Hays and Williamson. Calculate portfolio sizes
  using the filing-enriched, sector-specific graph before applying the hex mask.
  Use current-year jointly known parcels and require 20 observed homes and 95%
  unit and parcel coverage. Part 2 uses parcels observed in both years. Retain
  the raw percentage for clustering and report corporate share and the private
  100-unit share on the same denominator. Public, partnership and unresolved
  holdings contribute to the denominator when observed. [Ownership methods](../../scripts/reviews/landlord_portfolios/README.md)
- **Evictions:** recent 12-month mapped filings per 100 fixed promoted units
  and recent-minus-previous rate change, each half the score. Retain the
  reviewed source and case-assignment rules; historical share and percentage change are
  diagnostics only, not scored terms.
  Coverage checks span April 2, 2024–April 1, 2026, the two scored years.
  Ambiguous cases remain flagged and unassigned. Candidate hexes receive audit
  flags for potentially in-window cases, including missing or conflicting dates,
  but retain counts from uniquely mapped cases and remain eligible. A zero
  describes this mapped-filing proxy, not complete filing incidence.
  For already accepted cases, verified county-parcel links align every reliable
  address with one residential property's operational unit cell. Retain the
  original cell when that verification fails, with a review flag. Preserve
  source county, effective court and City scope. Part 3 uses the same crosswalk;
  raw geocodes and original ambiguity exclusions remain intact. See
  [decision 0015](../decisions/0015-residential-property-geography.md).
  [Decision 0016](../decisions/0016-reviewed-case-property-locations.md) adds
  source-pinned, case-specific property reviews. These verify the filing date,
  court and complete reliable-address set before applying a reviewed destination;
  other cases sharing an address cannot inherit the correction. An unresolved
  apartment number can remain flagged when the combined case evidence supports
  one property. No source address or housing-unit count is changed by that review.
- **Structure condition and property abatement.** Score each City category using all mapped CODE folders opened in the window, including investigator and department reports. A service-request number is optional. Check current and historical geographic support independently of missing or ambiguous service requests. Prefer the City property point, then a matched request location or a unique full-address location already known on the opening date. Each index equally weights recent cases per 100 units, cases per square kilometer and the signed rate change from the prior window.
- **Demolitions.** Each qualifying permit contributes its reviewed estimate of existing dwellings authorized for demolition. The score averages recent unit density, positive log change in units, and recent unit density on permits explicitly describing total demolition. The current assignment table and map report permits and estimated dwellings for the latest 24 months.
- **Amenities.** Use the Part 2 windows and require all category scores.

All eight indices require complete fixed recipes. Component clipping uses the
same p1/p99 method as Part 2, but the current reference is estimated from
2026 domain support. Signed event changes use ±q99(abs(change)), mapping zero
to 50 (also the flagged degenerate-scale value). Missing stays missing. A
zero-filing/zero-change eviction score can therefore be 25, not literal no risk.
Part 1 subsequently standardizes the eight indices using its eligible 2026
sample. Part 2 retains both component bounds and standardization from 2025.

## Eligibility and source scope

Require current FULL-purpose city-center membership, at least 20 fixed units,
current ownership evidence, usable event coverage, retrospective amenity
usability and every component of all eight indices. Do not require the cell
to pass the 2025 snapshot. Keep all 8,031 audit cells and explicit exclusions.

The dated event-domain reconstructions are reused as raw measures and rescored
for the current reference. They are not downloaded or geocoded again. Hays and
Williamson JP3 filing gaps, unlocated CODE folders, uncertain
amenity completeness and whole-hex boundary denominators remain limitations.
The retrospective current snapshot is not a leakage-safe forecast backtest.

## Reproduction

Reviewed property counts and Domain references enter through the promoted unit
surface ([decision 0017](../decisions/0017-reviewed-unit-counts-and-geography.md)).
Changes to that surface invalidate parcel-dependent ACS allocation and rent
crosswalks, ownership snapshots/indices, 311 rates and eviction rates before
current measurement is rebuilt. Both retrospective vintages use the same
reviewed inventory. Case ledgers mark Ben White's user-approved 170-unit proxy
as provisional ([decision 0018](../decisions/0018-ben-white-provisional-denominator.md)),
without removing filings or suppressing cells.

Adding a second project to a shared polygon can invalidate a former blanket
single-property match. Such filings retain their original accepted geocodes;
the review audit reports these changes separately from case exclusions.

With the reviewed local source reconstructions available, run:

```sh
Rscript scripts/features/build_code_folder_events.R
Rscript scripts/features/build_current_measurement.R
Rscript scripts/features/build_current_features.R
Rscript scripts/audits/features.R
Rscript scripts/part1/fit_baseline_clusters.R
```

Then review the newly fitted profiles before updating the label configuration,
freezing the model and regenerating maps, validation and neighborhood summaries.
The targets graph includes the current-measurement dependency, so the ordinary
feature builder cannot silently restore the superseded selected recipes.

Current source decisions, component scales, eligibility and checksum manifest
are under output/part1/measurement/. Canonical Part 1 outputs are overwritten
in place, not copied to another dated run directory. See the
[changelog](../../CHANGELOG.md) and [decision 0013](../decisions/0013-harmonized-measurement.md) and the
[ambiguity policy](../decisions/0014-eviction-ambiguity-keeps-cells.md).
