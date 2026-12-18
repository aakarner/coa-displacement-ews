# How many dwellings do Austin demolition permits cover?

> This audit documents an earlier run. See the [December release comparison](consolidation.md) for the published counts. Files under `output/` are generated locally.

The default current and paired cluster models use the reviewed dwelling estimates. The April 2026 current model includes 785 dwelling-demolition building permits in 2,694 eligible hexes over the two years ending April 1. Their best working estimate is **1,035 dwellings covered by the authorizations**. Replacing permit counts with dwelling estimates changes **30 hexes’ profiles (1.1%)**. The largest example shows why it helps to retain the raw dwelling count alongside the capped index.

## Santa Rita Courts

Austin issued BP `2025-160284` on January 5, 2026 for 16 buildings at 2300 E 2nd Street, with 52,848 square feet and 16 in its housing-unit field. HACA’s existing-site inventory identifies 97 homes, of which 37 were in the original buildings. The Historic Landmark Commission identifies the 11 original buildings for restoration and the other 16 for removal. Together these sources imply **60 existing dwellings in the demolition scope**. HACA’s 200-unit redevelopment plan describes the future site. [HACA existing-site inventory, slides 3–4](https://services.austintexas.gov/edims/document.cfm?id=465593#page=4) · [City demolition and restoration scope](https://services.austintexas.gov/edims/document.cfm?id=461804)

In hex 6169, four other recent permits each cover one dwelling. Recent activity therefore reads **5 permits**, **20 units using the City field**, or **64 units using the reviewed estimate**. The demolition index is 100 in all three cases. All three components already reach their percentile cap in the permit model. Santa Rita’s description also lacks the “total demo” wording, so its units enter the overall count and trend only. Attributing all 60 units to the permit point follows the production geography. It does not locate individual buildings on the site.

In a separate refit, changing just Santa Rita’s weight from one to 60, with all other reviewed weights held fixed, changes zero current scores or assignments. Its current profile is Nearby Amenity Activity in both runs. Using the City field everywhere places this same hex in Demolition-Permit Concentration despite its identical score, because the rest of the sample changes the standardized inputs and fitted centers. The paired model excludes this hex because its paired rent index is missing.

## April 2026 results

| Measure | One per permit | City field with fallback | Reviewed unit estimate |
|---|---:|---:|---:|
| Permits contributing records in recent window | 785 | 785 | 785 |
| Recent count in eligible hexes | 785 | 942 | 1,035 |
| Previous 24-month count | 972 | 1,199 | 1,244 |
| Mean demolition score, 0–100 | 7.53 | 6.77 | 6.78 |
| Correlation with the permit score, all hexes | 1.000 | 0.981 | 0.979 |
| Correlation in the 398 hexes with recent permits | 1.000 | 0.924 | 0.920 |
| Hexes changing profile vs. the permit model | — | 31 | 30 |
| Hexes in the demolition profile | 241 | 238 | 235 |

The reviewed model retains 225 of the 241 demolition-profile hexes, with 16 leaving and ten entering. Agreement across all eight profiles is 0.984 on the adjusted Rand index. On Cedar Avenue (hex 5116), permits for the fourplex at 1814 and the house at 1812 raise the recent count from two to five. Its preceding count stays at two. Its score rises from 33.3 to 62.7, moving it from Property Abatement Complaints to the demolition profile, now labeled Dwelling Demolition Concentration.

The reference distribution also changes. For example, the current 99th percentile for recent density increases from 24.96 permits to 33.26 estimated units per square kilometer. As a result, many single-house permits earn fewer points. The revised scores rise in 39 hexes, fall in 323, and stay the same in 2,332. These are changes in measurement at the same date.

## Paired 2025–2026 results

The paired analysis fits eight clusters to the same 2,515 hexes in 2025, then classifies both years using the weighted model’s 2025 scaling and centers. Compared with permit counts, weighting changes 48 profiles in 2025 and 45 in 2026. Year-to-year movers increase from 916 to **925**. Thirty-two hexes become movers and 23 cease to be movers. The number in the demolition profile changes from 205 to 198 in 2025 and from 220 to 217 in 2026.

## Estimation and verification

- The ledger covers all 9,080 unique dwelling-demolition building permits selected from the April 1, 2026 extract. Of these, 3,033 fall in at least one of the rolling windows. Across the full extract 146 unit fields are zero and three are blank. In the recent eligible sample, two of 785 are zero and none are blank. The field-only model substitutes one for missing or zero values.
- The reviewed model prioritizes a count for the permitted scope, then a dwelling type that implies a count (for example, a fourplex). It generally uses positive reported units elsewhere. Where units are missing, it uses the structure type or a flagged class or one-unit proxy. It includes evidence and the estimation method on each row. The reviewed value differs from the field-with-fallback value on 24 recent eligible permits. Most remaining estimates rely on the filed count. Unverified counts remain estimates.
- Building-level and property-level counts serve different purposes. For example, 1500 Royal Crest Drive had 286 recorded apartments in the prior CoStar inventory, but its permit concerns only Building 6 and reports 32 units. The sensitivity uses 32. Conversely, two separate Lamar Square building permits each report one unit, while their respective pre-issue addresses each had 12. The ledger records both inventory matches. It also identifies historical sibling permits that repeat a development-wide number, with provisional allocations where building detail is missing. Historical records outside the analysis windows received less project-specific review.
- The unit estimate measures potential physical dwelling loss. A nursing facility contributes zero assumed independent homes, and an unfinished ADU contributes zero assumed existing habitable units. A 648-coded permit at 900 Old Koenig Lane contributes zero because City records identify office and commercial buildings. These are explicit weighting decisions within the sensitivity. Neither occupancy, household displacement nor completion can be inferred from an issued BP. [City land-use documentation](https://services.austintexas.gov/edims/document.cfm?id=335624)
- A further sensitivity substitutes floor-area estimates for two unclear older multifamily records using 662 gross square feet per unit, the median of 29 earlier multifamily records without known sibling permits with recorded units and usable area. It also tests six units, as recorded on the sister permit, for one William Cannon building reporting one. That yields 1,040 recent units in the current eligible sample and the same current profile assignments. This tests those assumptions and provides no statistical confidence interval for the citywide total.
- All models preserve the permit cohort, issue dates, exact City mask, hex eligibility, other seven features, and total-demolition text flag. Each recalculates recent density, positive log-count change and density of total-demolition-flagged units, with equal component weights. The current analysis refits component scaling at 2026. The paired analysis freezes 2025 bounds at both dates. The one-per-permit rerun independently reproduces the production scores and assignments. Weighted profiles are matched by maximum cell overlap. The current model also checks that each named profile still has the highest centroid on its identifying indicator.

## Interpretation

The current map shows recent permits and estimated homes alongside the normalized score. The permit ledger gives the estimation source for each project. Permit counts capture how often an area sees demolition activity. Unit estimates capture the scale of those authorizations. The capped score can be identical for areas with substantially different numbers of homes at stake, as at Santa Rita.

## Production outputs

The production rerun reproduced the reviewed scenario’s demolition score and named profile for all 2,694 current hexes and all 2,515 paired hexes at each date. The other seven model inputs matched the permit-count baseline in all three comparisons. An independent rebuild reproduced the units, estimation method, evidence and source for all 9,080 ledger entries.

The current assignments (`output/part1/baseline_cluster_assignments.csv`) report `demo_latest_24mo` beside `demo_units_latest_24mo` for recent permits and estimated dwellings. The `previous_24mo` columns give the same measures for the preceding two years. The paired assignments (`output/part2/clusters/part2_cluster_assignments.csv`) add a `_2025` or `_2026` suffix for each cutoff. The [current map](../../site/index.html) shows recent permits and dwellings for every classified hex.

## Files and reproduction

Run `python3 scripts/reviews/estimate_demolition_units.py` and then `Rscript scripts/reviews/compare_demolition_unit_weights.R` from the repository root. The comparison uses the archived permit-count model under `output/demolition_unit_sensitivity/permit_baseline/`. Production reads the versioned permit ledger (local `config/demolition_permit_unit_weights_20260401.csv`) directly and verifies a one-to-one match with every qualifying BP in the pinned extract. Permit-by-permit estimates and evidence (`output/demolition_unit_sensitivity/permit_unit_estimates.csv`) · Hex-level results for all scenarios (`output/demolition_unit_sensitivity/hex_comparison.csv`) · Model comparison (`output/demolition_unit_sensitivity/model_comparison.csv`) · Score comparison chart (`output/demolition_unit_sensitivity/current_score_comparison.png`)
