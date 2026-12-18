# How the dwelling-demolition revision changed the Austin early warning system

> This audit documents an earlier run. See the [December release comparison](consolidation.md) for the published counts. Files under `output/` are generated locally.

This audit isolates the change in permit selection. The [unit-weighting audit](demolition-unit-weighting-2026-11.md) describes the subsequent production indicator and cluster results.

November 21, 2026. The current map uses the April 1, 2026 cutoff. Its recent permit window runs from April 2, 2024 through April 1, 2026. The comparison uses the production results immediately before the selection changed, including both City code-folder indicators.

## Which permits count

Each issued building permit for demolition of a dwelling contributes one event. Detailed demolition classes 645–648 cover one-family through multifamily buildings. The stated demolition target can qualify a dwelling under another class, or exclude an accessory or nonhousing target under a housing class. Project names and site addresses can describe an apartment complex even when the permit is for its pool. Eight permit-specific decisions resolve conflicting or amended descriptions in this extract. Those decisions should be rechecked if the City revises the underlying records.

- A garage apartment or ADU qualifies. A house and detached garage authorized on one building permit count once. A garage, pool, shed or carport removed on its own is excluded.
- Plumbing permits contribute no events. The audit identifies links by matching the plumbing permit’s master permit number to the building permit’s project ID. Separate building permits on the same site retain their own IDs.
- A generic description can qualify under a detailed dwelling class. A class 649 “detached structure” with no evidence of housing stays out. Relocation permits stay out.
- The measure counts authorizations. For example, building permit `2025-160284 BP` authorizes demolition of 16 multifamily buildings and contributes one event. Permit `2024-147432 BP` says the approved scope was corrected from a house to a detached garage or shed and contributes zero.

In the recent window, the full source selection fell from **1,498 to 972**. Removing 110 linked plumbing permits, one unlinked plumbing permit marked duplicate, 413 accessory-only permits, 25 generic structures with unresolved residential use, and two individually reviewed nonqualifying scopes took out 551. The revision admitted 25 commercial-coded building permits. Seven had a detailed multifamily class and 18 were in class 649. The latter include apartments, mixed-use projects with an explicitly named dwelling, and a nursing home. The source counts precede the City boundary and cluster eligibility screens.

## April 2026 indicator and profiles

| Measure | Before | Revised |
|---|---:|---:|
| Recent permits mapped inside the City study area | 1,451 | 952 |
| Hexes eligible for the current model | 2,694 | 2,694 |
| Previous-window permits in eligible hexes | 1,241 | 972 |
| Recent-window permits in eligible hexes | 1,195 | 785 |
| Recent permits flagged as total demolition in eligible hexes | 1,172 | 765 |
| Eligible hexes with any recent permit | 468 | 398 |
| Mean demolition index, 0–100 | 7.79 | 7.53 |
| Hexes in the demolition-permit cluster | 244 | 241 |

Across all eligible hexes, the old and revised indices have Pearson correlation **0.913** and Spearman correlation **0.901**. The many shared zeroes matter. Among the 475 hexes with a positive score under either definition, Pearson correlation falls to **0.741**. Seventy-seven hexes lose their last qualifying recent permit and seven gain their first. The mean absolute score change is 2.80 points across all eligible hexes.

The score still averages three equally weighted components. They are recent permit density, positive change in log counts from the previous two years, and density of recent permits whose description says “total demo” or “total demolition.” Each component uses its 1st and 99th percentiles for scaling. The current model estimates those bounds at the current cutoff. The paired model estimates them on the revised 2025 distribution and holds them fixed for 2026. Thus a hex can gain index points even when its own permit count stays flat.

The April model uses the same eight features and eight clusters. The other seven feature values match exactly on every eligible hex. **2,588 of 2,694 hexes (96.1%)** retain their named profile. The adjusted Rand index is 0.923. Of 106 movement cases, 97 involve the demolition cluster. That group retains 194 hexes, loses 50 and gains 47. The largest exchanges are with Lower Measured Pressure (27 leave demolition, 19 enter) and Higher Rents / Lower Vulnerability (18 leave, 10 enter). All 50 exiting hexes have fewer recent permits under the revised definition. Of the 47 entering hexes, only six gain a recent permit. The other 41 enter with the same recent count. For context, the current-sample 99th-percentile cutoff for recent density fell from 41.57 to 24.96 permits per square kilometer. Changes in comparison-window counts, component scaling and refitted centroids can change a profile assignment. Overall, 105 hexes change qualitative concern tier. These changes compare two methods applied at the same date. Average silhouette width was 0.209 before and 0.211 after. Mean agreement with the full fit across 100 subsamples was 0.919 before and 0.911 after (adjusted Rand index).

## Paired 2025–2026 analysis

The paired model uses 2,515 hexes with support at both dates. It estimates the profiles on the 2025 data, then assigns the 2026 observations to those fixed profiles. This answers a different question from fitting the April 2026 map on all 2,694 currently eligible hexes.

| Measure on the common sample | Before | Revised |
|---|---:|---:|
| Hexes in the 2025 demolition profile | 239 | 205 |
| Hexes assigned to that profile in 2026 | 281 | 220 |
| Hexes changing profile from 2025 to 2026 | 927 | 916 |
| Hexes moving to a higher qualitative tier | 359 | 337 |
| Hexes moving to a lower qualitative tier | 299 | 305 |
| Hexes moving from Low to High or Very high | 100 | 85 |

At each date, comparing methods gives 89 profile changes in 2025 and 112 in 2026. Adjusted Rand agreement is 0.934 and 0.914, respectively. The small net reduction of 11 year-to-year movers hides 62 hexes that cease to be movers and 51 that become movers.

## Reproduction

The annual outcome panel uses the same selection. Its 143,100 hex-year records reconcile to the qualifying permit locations, and the one- and three-year demolition labels reconcile to the annual counts. Recomputing historical jurisdiction coverage reproduced the previous coverage files byte for byte.

Run `Rscript scripts/reviews/compare_demolition_revision.R` after rebuilding the current and paired models. It uses the original artifacts preserved in `output/part1/demolition_revision/before/` and aligns the old and revised groups by reviewed profile. The output directory `output/part1/demolition_revision/` contains both per-hex comparisons, the complete current profile transition table, source additions and exclusions by permit ID, and a map of the demolition cluster’s local turnover. The all-row source selection audit is in `output/part2/demolitions/demolition_source_row_audit.csv`.
