# Analytical Workflow

The pipeline follows the proposed methods report directly.

```mermaid
flowchart TD
  raw["Raw and cached source data"] --> streams["Source-specific processing"]
  streams --> units["Canonical parcel unit hierarchy"]
  units --> acs["Dasymetric ACS allocation"]
  streams --> features["Hex features by vintage"]
  acs --> features

  features --> p1["Part 1: baseline clustering"]
  p1 --> frozen["Frozen feature transform, centroids, and labels"]

  future["New feature vintage"] --> p2["Part 2: nearest fixed-cluster assignment"]
  frozen --> p2
  p2 --> transitions["Transitions, confidence, and global drift"]

  panels["Historical hex-year feature and outcome panels"] --> p3["Part 3: supervised forecasts"]
  p3 --> forecasts["1- and 3-year eviction and demolition forecasts"]

  p1 --> outputs["Maps and dashboards"]
  transitions --> outputs
  forecasts --> outputs
```

## Shared Data Layer

Each source processor has one substantive responsibility and writes a durable
artifact. `_targets.R` is the only canonical orchestrator. The former
`02_process_data.R` script is archived because it mixed transformations,
dependency management, API behavior, and joins in one execution environment.

The model uses three displacement proxies (ACS rent pressure, eviction
filings and demolition pressure weighted by estimated dwellings), one
socioeconomic vulnerability index and four smoke signals. The smoke signals
measure private portfolio ownership at the 50-unit threshold, amenity
openings, structure-condition cases and property-abatement cases. Both
case measures use all reporters in the City CODE system. Corporate share,
the 100-unit cutoff, land value and sales remain available for comparisons.

The 8,031-cell H3 surface expands the original Census-2021 grid to cover the
adopted City boundary, preserving every original cell ID. Part 3 uses 6,283
cells whose projected point-on-surface falls inside the expanded June 1, 2026
City of Austin FULL polygon. Retaining the larger grid supports Part 1, Part 2,
and boundary diagnostics without treating all grid cells as eligible Part 3
locations. See [decision 0021](../decisions/0021-dogs-head-study-boundary.md).

Time-indexed features must retain their observation cutoff and source vintage.
No Part 3 predictor may contain information published after the forecast origin.

## Part 1

The current implementation evaluates the baseline and amenity-augmented
k-means specifications for multiple values of `k`, including silhouette, gap,
and repeated-subsample stability diagnostics. The adopted model uses eight clusters
and [eight standardized inputs](cluster-methodology.md).

Spatially blocked model-selection and other expensive sensitivity checks are
run separately through `_targets_review.R`. They support an explicit
re-baseline decision but are not dependencies of routine production runs.

The frozen model artifact stores all transformations needed for later updates.
This is essential: preserving centroids while recomputing standardization on a
new year would still redefine the groups.

## Part 2

For a new vintage:

1. Build the same named features with the new cutoff.
2. Apply the baseline means and standard deviations.
3. Assign each complete hex to the nearest frozen centroid.
4. Calculate distance to the chosen centroid and margin from the second-nearest
   centroid.
5. Flag boundary cases and observations outside their cluster's baseline
   distance envelope.
6. Compare assignments with the preceding vintage.
7. Monitor the citywide share of low-confidence assignments for data drift.

The frozen Part 1 model must reproduce its original assignments. The
retrospective Part 2 model fits its own April 2025 baseline on 2,515
commonly covered cells. It holds the component bounds, standardization and
cluster centers fixed for April 2026. Both years use the same eight measures,
a common six-vintage rent geography and signed changes in eviction and CODE
rates. See the [historical methods](historical-cluster-comparison.md) and
[paired results](../audits/consolidation.md#paired-comparison).

## Part 3

Predictors at time `T` consist of prior smoke signals, vulnerability, existing
proxy pressure and trends, and spatial context. The initial pilot has four
distinct future outputs:

- eviction filings within 1 year;
- eviction filings within 3 years;
- residential demolitions within 1 year; and
- residential demolitions within 3 years.

The pilot compares separate outcome-by-horizon models with a joint multi-task,
multi-horizon candidate. The joint candidate may share relationships across
tasks, but it must retain four outcome-specific predictions rather than
collapsing evictions and demolitions into a composite label. It advances only
if historical backtesting shows that sharing information improves at least one
output without materially degrading another. False-negative performance and
calibration are reported for each output.

For the annual pilot, the forecast origin is December 31 of year `T`. The
1-year label counts events during calendar year `T + 1`; the 3-year label sums
events from `T + 1` through `T + 3`. Evictions are unique filed cases, regardless
of later disposition, and demolitions are unique issued residential-demolition
building permits, including multifamily dwellings and excluding accessory-only projects and plumbing permits. Counts are retained as the modeling outcomes; historical occupied
rental units and residential units will supply task-specific exposure measures
when the predictor panel is built.

Outcome coverage is indexed to time within the fixed current-full study
geography. Williamson addresses pass through a cached local public-address
match, City of Austin public ArcGIS locator, U.S. Census Bureau batch geocoder,
and targeted ArcGIS World refinement. The external stages transmit only an
opaque address ID and cleaned address string; address-bearing caches and review
artifacts remain in ignored `output/` paths. The authenticated World stage
revisits only City-relevant unresolved or Census-interpolated records and is an
active offline-cache dependency of the Part 3 panel. A reliable filing point
must fall inside the exact current FULL polygon as well as its source county and
effective court geography; sharing an H3 cell with the City is not sufficient.

Eviction source coverage uses the versioned 2024 Census county assignment plus
the official Williamson precinct map applicable in each period. Travis JP1-JP5
cover the 5,867 current-full Travis cells. Of 296 current-full Williamson cells,
the supplied court periods cover 128 in 2020-2021 and 266 from 2022 onward; the
30 cells assigned to current JP3 remain missing. All 120 Hays cells also remain
missing. Cases with multiple plausible in-source hexes or mixed in-source/out-of-source
addresses remain flagged and unassigned. Candidate hex-years retain counts
from uniquely mapped cases, with separate ambiguity audit flags. A zero means
no accepted mapped filing, not complete evidence of no filings.

Demolition source coverage is reconstructed by replaying effective-dated City
jurisdiction baselines and actions from the first day of each observed annual
interval through its December 31 cutoff, capped at the source's observed-through
date. The interval is covered only if every state is resolved as FULL, LTD, or
2MILE; midyear entry into coverage, ambiguous, unsupported, and unresolved
states remain explicit so they cannot be mistaken for full-year zero events.
The historical replay establishes whether the City permit source covered a
selected cell-year; it does not change the fixed prediction geography.

Using the study boundary including Dog’s Head for every year produces a retrospective
history for today's City footprint. It does not reconstruct whether a location
was legally inside Austin on its filing or permit date. A contemporaneous-city-
limits analysis would require a different, explicitly time-varying study
geography.

Rent growth and county-adjusted real land-value growth remain possible later
outcomes, but they are deferred until the eviction and demolition pilot is
evaluated. Five-year forecasts are outside the pilot scope. Outcome availability
is explicit: an unavailable label is missing, while zero means that the source
covered the hex and period and observed no event.

`config/forecast_outcomes.csv` is the machine-readable outcome contract.
`output/part3/forecast_readiness.csv` validates the pilot outcome panels and
labels and reports the historical predictor panel as the next incomplete
dependency. A complete label window is not, by itself, a model-ready backtest
origin: all predictors must also exist as of that origin.
