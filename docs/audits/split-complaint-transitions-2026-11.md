# How the split-complaint baseline changes the Austin transitions

> This audit documents an earlier run. See the [December release comparison](consolidation.md) for the published counts. Files under `output/` are generated locally.

**Historical 311-linkage analysis.** The [corrected baseline and transition comparison](all-code-folder-baseline-2026-11.md) uses the complete City folder export regardless of reporter or service-request number.

**November 20, 2026.** Replacing aggregate 311 with two equal-weight complaint indices and moving from seven clusters to eight raises the share of hexes changing profile from 36.2% to 37.4%. The comparison uses the same 2,515 hexes under both specifications. Each specification assigns April 2026 observations to its own frozen April 2025 centers. This measures the joint effect of the two specification changes on classification.

## Changes by hex

| April 2025 to April 2026 | Previous seven | Adopted eight | Difference |
| --- | ---: | ---: | ---: |
| Changed cluster | 910 | 940 | +30 |
| Stayed in cluster | 1,605 | 1,575 | −30 |
| Higher concern tier | 367 | 375 | +8 |
| Lower concern tier | 296 | 298 | +2 |
| Same concern tier | 1,852 | 1,842 | −10 |
| Low to High | 91 | 86 | −5 |
| Low to Very high | 17 | 14 | −3 |

Of the 940 movers, 818 also moved under the old specification and 122 are newly classified as movers. Conversely, 92 former movers now stay in their 2025 group. The two models agree on the direction of concern change for 2,305 hexes (91.7%). Six reverse direction. The other 204 disagreements are between a tier change and staying in the same tier. In the separate 2026 refit sensitivity, 135 assignments (5.4%) differ from fixed assignment under the new specification, compared with 104 (4.1%) previously.

## What distinguishes the two complaint profiles

| Paired-sample profile | 2025 hexes | 2026 hexes, fixed centers | Retained from 2025 | Entered | Exited |
| --- | ---: | ---: | ---: | ---: | ---: |
| Structure condition | 103 | 112 | 45 (43.7%) | 67 | 58 |
| Property abatement | 167 | 215 | 66 (39.5%) | 149 | 101 |

The largest flow into abatement came from lower measured pressure (79 hexes), and 41 went the other way. Structure condition exchanged 14 hexes going to eviction filings and 18 arriving from eviction filings. Only nine moved from structure condition to abatement and five in the reverse direction. The complaint streams also ranked differently as contributors to the change in distance to the two centers: abatement supplied the largest contribution for 195 of the 940 switches and structure condition for 101.

In the independent 2025 fit, structure-condition hexes averaged 1.00 standard deviations above the common-sample mean on demographic vulnerability, 0.93 on ownership and 0.66 on evictions. Abatement hexes averaged +0.44, −0.27 and −0.18, respectively. On the larger 2,694-hex standalone April 2026 map, the two complaint groups contain 112 and 272 hexes. Part 1 uses current-only eligibility and scaling. Its raw cluster IDs cannot be used to interpret the independently estimated Part 2 centers.

## Investigator reports and Repeat Offender Program

The measures count unique geographically eligible Code Officer service requests linked to City-coded folders. In the two streams on the paired hexes, four requests carried a positive investigator flag in the year ending April 1, 2025, and zero carried that flag in the year ending April 1, 2026. The direct program flag gives a different picture. The City marked 598 structure-condition and 86 abatement requests as program-related in the first year, and 624 and 66 in the second. Investigator and program flags describe different fields. Standalone enforcement folders lacking a qualifying service request are outside this baseline. The transitions describe changes in reported and recorded conditions and cannot quantify an independent program or complaint effect.

### Coverage check against the full City folder export

The v2 export contains 329,459 distinct folder IDs. For this check, the unit is one folder and the date is its opening date. Of the 27,997 folders opened April 2, 2025 through April 1, 2026, 276 had the reporter “Investigator” after trimming spaces and ignoring case. All 276 had a blank service-request number, including 40 structure-condition and 88 abatement folders. The public Code case snapshot also has a blank number for each of the 276 when joined by case ID. Two additional folders with a named investigator or the reporter “inspector” also had blank numbers. The last investigator folder opening linked to the selected Code Officer request extract was February 19, 2025. The export does not document why City staff entered the records this way.

| Folders explicitly flagged as Repeat Offender Program related | All folders | Matched Code Officer request | Blank request number | Number present, unmatched |
| --- | ---: | ---: | ---: | ---: |
| Structure condition | 2,175 | 711 | 1,464 | 0 |
| Property abatement | 85 | 77 | 8 | 0 |
| Other categories | 38 | 30 | 7 | 1 |
| Total | 2,298 | 818 | 1,479 | 1 |

Of the 1,479 program folders with a blank number, 1,452 list “COA Department” as reporter and two list “Investigator.” Of the 1,464 unlinked structure-condition program folders, 1,440 list “COA Department.” Later records reinforce the distinction between reporter and program status. From April 2 through the last opening date in the file, November 10, 2026, there are 806 investigator folders, including 751 explicitly program-related. All 806 lack a request number.

For the 788 matched program folders in the two complaint streams in the analysis year, each has a distinct request number and its request falls within the same year as its folder. Of these, 624 structure-condition and 66 abatement requests contribute on the paired cells. To locate the missing program folders, we interpreted their property X/Y as Texas Central State Plane US survey feet (EPSG 2277), transformed them to the study projection, and checked both the full-purpose City polygon and unique intersection with a paired hex. Among 14,268 linked two-stream records with usable coordinates from both sources, the median separation between folder and request locations was 0.55 m. The two sources assigned the same hex for 13,754 of 14,243 records mappable by both methods (96.6%).

All 1,472 program folders without request numbers in the two streams had coordinates. **1,252 fell inside the paired study area**, including 1,244 structure-condition and eight abatement folders. Together they span 53 hexes, 56 parcel IDs and 151 distinct parcel/opening-date combinations. The preceding year had 803 unnumbered structure-condition program folders on paired hexes, compared with 1,244 in the latest year. A count of folders captures the volume of case openings. The parcel-day count illustrates how strongly those openings concentrate at the same places and times. The program flag records the City's designation on a complaint folder. Program inspections or other activity without a complaint folder are beyond the scope of this export.

The cross-check uses `data/CC_Folders_2016_2026_v2.csv`, the local `cc_folder_code_requests.csv` and `cc_folder_portal_cases.csv` snapshots in `data/raw_311`, the April 2026 event window in `output/part2/311`, and the common comparison mask in `output/part2/matrix/part2_eligibility_by_hex.csv`.

## Reproduction and outputs

Run the canonical Part 1 feature, fit, freeze, map and audit stages. For the retrospective comparison run the following scripts in order from the repository root after building the input domains and the v2 request crosswalk.

```sh
Rscript scripts/part2/build_feature_matrix.R
Rscript scripts/part2/analyze_cluster_comparison.R
Rscript scripts/part2/analyze_cluster_concern.R
Rscript scripts/part2/visualize_cluster_comparison.R
Rscript scripts/part2/visualize_low_to_high_concern.R
Rscript scripts/reviews/compare_split_complaint_transitions.R
```

The last step joins the prior seven-cluster snapshot in `output/part1/split_311/prior_seven` to the new results by hex ID and checks exact agreement of the two sample memberships. It writes all 64 named flows, both movement cross-tabs and the cell-level comparison to `output/part2/split_complaint_comparison`. The map panels, transition heatmap and profile heatmap are in `figures/part2`. The current interactive baseline map is in `site/index.html`.
