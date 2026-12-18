# Austin CODE complaint folders in the eight-cluster baseline

> This audit documents an earlier run. See the [December release comparison](consolidation.md) for the published counts. Files under `output/` are generated locally.

**November 20, 2026.** The production baseline now counts one City CODE folder per opening in the structure-condition and property-abatement streams, regardless of reporter or whether the folder has a 311 request number. The earlier baseline started with selected 311 requests and could only retain investigator reports that linked to those requests. The error occurred at the initial choice of records, before reporter filtering, geocoding or clustering.

## Reconciliation of the source with the cluster inputs

The ledger retains all 329,459 distinct folder IDs in the full City export. Category comes from the City's folder description and time from the opening date. A folder with a request number and a City record contributes once. Separate City folder IDs count separately, even when they share a request, parcel or inspection day. Other City categories are retained in the ledger. Only the two agreed categories feed the model.

For each folder, the pipeline uses the City's property point (Texas Central State Plane, US survey feet, EPSG 2277). When that point is unavailable, it uses a usable coordinate from a linked Code Officer request or an exact full-address match with a single City property point known by the opening day. Unit designations are retained. A point must be inside Austin's full-purpose boundary and uniquely assigned to a hex. Both model runs keep the established coverage, unit and geographic eligibility screens. The latest year (April 2, 2025 through April 1, 2026) had 8,439 structure-condition and 10,849 abatement folders in the export. Of these, 39 and 67 respectively lacked a usable location after fallback. Other folders fall outside the paired geography or eligibility screens.

| On the 2,515 paired hexes | All folders | Blank 311 number | Investigator reporter | Repeat Offender Program flag | Program flag and blank number |
| --- | ---: | ---: | ---: | ---: | ---: |
| Structure condition, year ending April 1, 2025 | 5,294 | 950 | 24 | 1,406 | 803 |
| Structure condition, year ending April 1, 2026 | 6,728 | 1,687 | 22 | 1,870 | 1,244 |
| Property abatement, year ending April 1, 2025 | 7,677 | 443 | 14 | 102 | 14 |
| Property abatement, year ending April 1, 2026 | 8,090 | 446 | 46 | 75 | 8 |

The former 311 measure included 624 program-related structure requests and 66 abatement requests in the latest year. The corrected indicators include all 1,252 previously identified program folders lacking a service-request number on paired hexes. The structure count also changes because location now follows the property recorded on the folder wherever available. The investigator count uses the case-insensitive “Investigator” reporter label. Other reporter values also enter the model. Program-flagged folders measure documented case activity, which can be concentrated in inspections at a small set of properties.

## Clusters and transitions

The April 2026 Part 1 fit uses the same 2,694 eligible hexes, eight standardized inputs with equal weight, and eight clusters. All eight centers were refitted. The substantive profile label changes on 161 hexes compared with the earlier 311-linked eight-cluster map. The structure-condition profile contains 82 hexes (previously 112) and the abatement profile 227 (previously 272). Cluster sizes count places, while complaint totals count opened folders. The structure-condition group has the highest vulnerability and elevated eviction activity. The two complaint profiles retain the Moderate tier.

For Part 2, each specification fits its own 2025 centers on the same 2,515 cells and assigns April 2026 observations to those frozen centers.

| April 2025 to April 2026 | Original seven clusters, aggregate 311 | Eight clusters, linked 311 only | Eight clusters, all CODE folders |
| --- | ---: | ---: | ---: |
| Changed cluster | 910 | 940 | 927 |
| Higher concern tier | 367 | 375 | 359 |
| Lower concern tier | 296 | 298 | 299 |
| Same concern tier | 1,852 | 1,842 | 1,857 |

Relative to the linked eight-cluster model, 49 hexes newly register as movers and 62 former movers stay in their 2025 profile. Both models identify the other 878 movers. Under the full-folder model, the structure-condition group grows from 104 to 117 on the paired sample, with 51 retaining the profile. Abatement grows from 173 to 215, with 72 retaining the profile. Part 1 and Part 2 have different eligibility, scale references and training dates. These transitions describe changes in measured profiles, and do not estimate causal program effects.

## Verification and reproduction

Build the ledger with `Rscript scripts/features/build_code_folder_events.R` before rebuilding the canonical current measurement, features, Part 1 fit and maps, and the Part 2 feature matrix, comparison, interpretation and maps. The targets graph includes the ledger dependency. Run `Rscript scripts/reviews/compare_split_complaint_transitions.R` after the Part 2 interpretation to reconcile reporter, program and linkage counts to the actual numeric feature inputs. The script also compares the archived linked-only run by hex ID.

The regression audit checks every original folder ID, date, reporter and program flag, and compares the two modeled categories directly to the raw export. It independently assigns the unnumbered program locations in the latest window to the grid, then reconstructs both complaint indices and their score components. The outputs include the [interactive baseline map](../../site/index.html), [Part 2 transition heatmap](../../figures/part2/part2_cluster_transition_heatmap.png), and paired counts by reporter and program (`output/part2/split_complaint_comparison/complaints_by_reporter_and_program.csv`).
