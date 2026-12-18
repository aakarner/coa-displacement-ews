# Three versions of the Austin displacement pressure analysis

The [live map](https://aakarner.github.io/coa-displacement-ews/) uses the
**Combined** column, published December 18, 2026 in [commit 8a73b2e](https://github.com/aakarner/coa-displacement-ews/commit/8a73b2e99a15156cd9866126345c3f0fe392a98e).
**Public** in these historical comparisons means the November 20 map
(`d251d14`). **Local** means the interim analysis before the grid expansion
was integrated. All three use an April 1, 2026 observation cutoff.

See the [rebuild guide](../quickstart.md#consolidated-baseline) for the inputs
and checks. The optional interactive comparison and CSVs are generated locally.

## Current model

| Measure | Public | Local | Combined |
| --- | ---: | ---: | ---: |
| Grid cells | 8,031 | 7,950 | 8,031 |
| Eligible | 2,693 | 2,694 | 2,694 |
| Homes covered, rounded | 446,500 | 447,238 | 447,238 |
| Structure cases | 7,077 | 7,078 | 7,078 |
| Abatement cases | 8,795 | 8,795 | 8,795 |
| Filings | 10,738 | 10,742 | 10,742 |
| Permits | 1,195 | 785 | 785 |
| Estimated homes on permits | — | 1,035 | 1,035 |

Counts use the eligible sample for each version. CODE and court windows
span 12 months. Demolition windows span 24 months. The older permit series
included linked trades and accessory structures and missed some multifamily
buildings. The revised score uses estimated homes covered by qualifying
authorizations. The demolition event counts represent issued permits.

| Current profile | Public | Local | Combined |
| --- | ---: | ---: | ---: |
| Lower pressure | 898 | 886 | 889 |
| Higher rents | 661 | 686 | 686 |
| Amenities | 134 | 126 | 125 |
| Ownership | 337 | 360 | 360 |
| Property abatement | 226 | 222 | 221 |
| Structure condition | 83 | 80 | 81 |
| Demolition | 245 | 225 | 224 |
| Eviction filings | 109 | 109 | 108 |

Profiles are matched on their distinguishing measures after refitting. Raw
cluster IDs are arbitrary. The public ownership profile uses a composite
corporate index. The two revised fits use the percentage of observed homes
in presumed-private portfolios with 50 or more estimated units. The combined
share is 42.8%. Both comparisons retain the private 100-unit and corporate
shares for context. The revised eviction input continues to pool all filings.
Repeat status is descriptive in assignment files and omitted from popups.

| Change on shared hexes | Public to combined | Local to combined |
| --- | ---: | ---: |
| Shared cells | 2,693 | 2,694 |
| Changed profile | 245 | 12 |
| Higher concern | 103 | 2 |
| Lower concern | 117 | 4 |
| Different profile within tier | 25 | 6 |

The combined fit retains 286 of 337 public ownership hexes, 182 of 245
demolition hexes and 101 of 109 eviction hexes. All 360 local ownership
hexes stay in that profile. The only current indicators with numerical
changes from the local run are vulnerability and amenity activity. The
mean absolute changes are 0.0013 and 0.0191 points respectively. The
eight-cluster solution has a mean silhouette of 0.216 and a mean subsample
adjusted Rand index of 0.910. The eight profiles were retained for continuity
and substantive interpretation. They overlap, so a change of label alone
is weak evidence of a large substantive difference.

## Geography and inventories

All 7,950 prior IDs are retained. Dog’s Head adds 81 grid cells and brings
87 more centers inside the study boundary. None of the 88 cells centered in
the annexation has enough observed housing for a current classification.
The full grid gains 952 homes from inventory review. The current classified
sample gains about 738 homes because eligibility applies separately.

| Hex and property | Published homes in hex | Combined homes in hex |
| --- | ---: | ---: |
| 653 · Monterey Ranch | 750 | 1,072 |
| 5108 · Booker T. Washington | 70.22 | 286.22 |
| 5626 · Bouldin Oaks | 2 | 145 |
| 6894 · North Bluff | 33 | 304 |

Bouldin Oaks is the sole addition to the current sample. North Bluff shifts
from eviction concentration to lower measured pressure. Its filing pressure
score drops from 85.3 to 31.6. Five filings remain in the recent window.

## Paired comparison

Each version fits its April 2025 baseline and holds its scales and centers
fixed for April 2026. The public historical model used seven profiles and
a selected 311 series. The public current map already used eight profiles.
The revised comparison uses the same eight measures as the current model,
with paired support and its own standardization.

| April 2025 to April 2026 | Public | Local | Combined |
| --- | ---: | ---: | ---: |
| Paired hexes | 2,515 | 2,515 | 2,515 |
| Changed profile | 912 | 919 | 920 |
| Higher concern | 368 | 343 | 345 |
| Lower concern | 296 | 304 | 304 |
| Different profile within tier | 248 | 272 | 271 |

The public and combined runs have 2,514 paired hexes in common. Bouldin
Oaks enters. North Bluff has coverage for 259 of 304 units in both ownership
years, below the 95% requirement. Across the shared cells, the direction
of tier movement differs in 374 cases. The net counts conceal spatial
differences. The local and combined paired models agree on all 2025 profiles
after matching. Two 2026 labels change, both from lower pressure to amenity
activity, in hexes 3725 and 4540. These are version differences. Within the
combined series, 920 hexes (36.6%) changed profile over time. The tiers
describe pressure and vulnerability. They do not establish household moves.

## Outcome panels and validation

The one- and three-year labels for both outcomes passed their data contracts.
The historical panels count filings and qualifying demolition permits.
In complete years the published, local and combined panels respectively
contain 41,944, 41,943 and 41,944 filings and 11,392, 8,672 and 8,672 permits.
No predictive model was trained. The historical predictor panel remains
outstanding. The internal CoStar overlay stays separate from the map.

The reference replay used the archived ownership and demolition bounds.
It reproduced all 49 cells of the published transition table. The current
comparison used the archived map for public assignments and checked all
eight displayed scores against the replay. The sparse R implementation of
the byte-bigram similarity test reproduced every saved ownership link and
parcel membership in both years for both filing-enriched and appraisal-only
graphs. Both years also matched on the sector-specific assignments.

The [version audit](../../scripts/audits/consolidation.R) writes the hex
tables, indicator comparisons, transitions and annual totals locally.
The GitHub Pages workflow serves only the contents of `site/`.
