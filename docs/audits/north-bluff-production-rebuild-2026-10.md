# North Bluff production rebuild — October 8, 2026

The approved North Bluff repair is now in production. Current measurements,
Part 1 clusters and maps, paired Part 2 measurements and clusters, and annual
eviction outputs and forward labels have been rebuilt. All 51 R/Python test
scripts pass. The analysis cutoff remains April 1, 2026; the grid and adopted
April 29, 2026 full-purpose boundary are unchanged.

## Scope and conservation

The batch incorporates 271 individually supported manufactured homes at North
Bluff Estates, with source-year ownership and a shared park reference. The
[North Bluff evidence audit](north-bluff-cell-6894-2026-10.md) documents the
account deduplication, City address corroboration and property convention.
All earlier approved reviews remain active. The separate
park omission screen remains a candidate
queue; this rebuild adds none of those unreviewed homes.

Only cell 6894 changes its operational unit count: 33 to 304. Gridwide units
increase from 519,390.75 to 519,661.75, exactly 271. These totals include retained
out-of-scope computational cells and are not City housing estimates.

Every accepted/excluded case status, assigned cell, original cell and filing
date matches the archived pre-rebuild ledger. Eighteen cases gain verified park
property links, including all five recent filings. The recent window is
April 2, 2025–April 1, 2026. No new geocoding or source download was performed.

## Current map and case-study area

| Measure for cell 6894 | Before | Rebuilt |
| --- | ---: | ---: |
| Operational housing units | 33 | 304 |
| Recent mapped filings | 5 | 5 |
| Filings per 100 units | 15.15 | 1.64 |
| Eviction pressure index | 85.28 | 31.54 |
| Display cluster | 7: Eviction-Filing Concentration | 1: Lower Measured Pressure |

The Part 1 sample remains 2,693 cells with exactly the same eligible IDs.
Only two cells change substantive profile: 6894 moves from eviction concentration
to lower measured pressure, and 6202 moves from selected 311 activity to eviction
concentration. The other 2,691 cells retain their profiles (99.93%). These are
changes between analytical versions, not evidence of neighborhood change over time.

Hillside on Cannon (6896) and Logan's Mill (6906) remain in display cluster 7,
with 39/237 and 26/256 recent filings per mapped housing units respectively:
16.46 and 10.16 filings per 100 units. All nine surrounding case-study cells
retain their previous profiles, including the seven cluster 5 cells. Updated
meeting figures and values are in `output/meeting_scenarios/`.

All seven profile anchors remain supported. The eviction profile has 122 cells,
each with recent filings, averaging 13.6 filings per 100 units. The current
seven-domain silhouette is 0.22099 and mean subsample adjusted Rand index is
0.95705. The usual 100 gap bootstraps and 100 stability replicates were retained.
Labels are reviewed typologies, not calibrated displacement probabilities.

## Paired comparison

Part 2's common sample falls from 2,515 to 2,514, solely because cell 6894 lacks
sufficient historical ownership support. Forty-five recovered homes have no
supported 2024 ownership classification. The jointly observed cohort is
259/304 units and parcels (85.20%), below the unchanged 95% requirement.
Current evidence was not copied backward to fill that gap. The cell still meets
current Part 1 requirements, where its ownership unit coverage is 100%.

After matching nominal model IDs by centroid profiles, three shared cells change
their 2025 baseline profile and none changes its fixed-definition 2026 profile.
Within the new paired analysis, 914 cells change profile between dates, compared
with 913 in the previous 2,515-cell analysis. These counts have different cohorts.
The new comparison has 368 cells moving to a higher concern tier, 296 to a lower
tier and 1,850 staying in the same tier. The low-to-high derivative map has been
regenerated (92 Low-to-High and 17 Low-to-Very-high cells).

## Validation and reproducibility

All 51 `tests/test_*.R` and `tests/test_*.py` scripts pass, including source pins,
current/paired measurement reconstruction, exact frozen-model reassignment,
annual/paired case parity, reviewed property integrity and spatial boundaries.
The long property-review regression ran independently during measurement
processing; the final suite incorporates that passing result without repeating it.
One test initially assumed the previous arbitrary Part 2 cluster IDs and exact
old filing-rate means. It now checks the seven approved substantive categories,
independent centroid/event anchors and the written rates against recomputed data.
Its rerun passed 280 checks and 90 checksum pins. Production logic was unchanged.

The case-study map and paired comparison maps were visually inspected. The
current interactive map, neighborhood summaries, principal figures and paired
concern products have been regenerated. Source files, municipal geography,
coverage rules and the 20-unit threshold remain unchanged. The original
unit-estimation inputs/models were retained; the approved review overlay was
promoted before rebuilding unit-dependent measures. Demolition and amenity
sources/snapshots were unchanged and their pinned inputs were verified.
Part 3 forecasting model training remains paused.

The local archive and comparison products are under
`output/north_bluff_rebuild_20261008/`: `before/`, `before_manifest.json`,
`rebuild_comparison.json`, profile mappings/transitions, changed property links,
cell 6894's paired exclusion and `test_results.json`. Detailed case artifacts
remain local/ignored. `scripts/audits/north_bluff_rebuild_20261008.R` independently
reproduces the principal conservation and before/after checks.

The run used the production stage scripts in dependency order with cached
inputs, matching the previous rebuild workflow; it does not claim a complete
refresh of the legacy `{targets}` metadata store. Stage logs and orchestration
are under `tmp/north_bluff_rebuild_20261008/`; a copy of the run scripts is retained
in the output archive's `reproduction/` directory. Historical staging scripts
require the saved pre-repair endpoint rather than the now-repaired live outputs.

## Interpretation limits

The 271 homes use one verified park reference in cell 6894. This convention does
not place every dwelling physically inside that cell: the park spans three cells,
and the available address records do not locate individual lots. Household
occupancy is not established by account counts. The lower measured-pressure
classification does not mean zero displacement risk. Filings remain filings,
and selected Code Officer requests remain requests rather than verified violations.
