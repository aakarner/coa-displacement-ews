# Corporate ownership and ACS tenure

> This audit documents an earlier run. See the [December release comparison](consolidation.md) for the published counts. Files under `output/` are generated locally.

November 20, 2026. The current ownership measures overlap substantially with renter geography, especially at the original ACS block-group scale. They describe broadly classified entity ownership and its spatial concentration; they do not establish institutional ownership, landlord portfolio size, or displacement risk. The findings support a more precise label and a sensitivity test of the three-component ownership index.

## Classifier provenance and interpretation

The EWS imports the pinned `historical_ownership.py` classifier from the sibling `landlord-mapper` checkout, using commit `cd686394e51467541d5463422dcf7bed4aa9fee9` and the checksum in `config/ownership_snapshot_spec.json`. The original `target_helper_functions.R` also uses a broad list of entity suffixes and real-estate name markers. The pinned classifier uses the bounded patterns in `standalone_corporate_parcels.R`, preserves unknown evidence, and combines owner rows conservatively. It is not identical in every implementation detail to the original R classifier.

Corporate ownership requires residential property, a positive financialized-name flag, and a negative owner-occupancy flag. Occupancy evidence includes owner-mailing/situs address matches and homestead evidence. Name markers include LLC, LP, INC, and related suffixes; sector words and stems such as INVEST, HOLDING, MANAGE, and REALT; and broad markers such as digits and foundation/association-related stems. These are screening rules, not verification of a firm's size, financing arrangements, or conduct.

The full landlord-mapper workflow also contains business-record enrichment and owner-linkage routines (`_targets.R` and `final_output_helper_functions.R`) intended to connect properties into ownership groups. The three EWS ownership components use classification flags and parcel/unit counts, not those ownership-network groups. Borrowing the initial broad screen therefore does not import the full workflow's information about connections among owners.

The selected current EWS index equally averages three percentile-clipped 0-100 components:

- `pct_corporate_units`: corporate-classified units divided by units on parcels with known corporate and financialized flags.
- `corporate_owned_units_per_km2`: those corporate units divided by whole-hex area.
- `pct_financialized_owner_parcels`: parcels with a positive entity-name flag divided by the observed parcel count.

This third component does not require the non-owner-occupied condition. Neither it nor corporate unit share uses rental units as its denominator. The current support screen requires at least 20 observed units and at least 95% coverage of fixed residential units and parcels. See [current measurement](../methods/current-measurement.md) and [historical ownership](../methods/historical-ownership.md).

## Comparison with unstandardized tenure

The primary comparison uses the current April 1, 2026 measurement file, 2025 appraisal ownership, and 2020-2024 ACS estimates. Renter share is calculated directly as `100 * B25003_003E / B25003_001E`: renter-occupied units divided by all occupied units. The [Census B25003 definitions](https://api.census.gov/data/2024/acs/acs5/groups/B25003.html) distinguish this from renter counts or a vulnerability-index score. At hex scale this is the project's existing residentially allocated ACS percentage, without index normalization. The script verifies that the recomputed ratio equals `pct_renter`.

Across the 2,694 current cluster-eligible hexes:

| Ownership measure | Pearson r with renter share | Spearman rho | Linear R-squared |
| --- | ---: | ---: | ---: |
| Corporate unit share | 0.538 | 0.479 | 0.290 |
| Corporate units per square kilometer | 0.446 | 0.492 | 0.199 |
| Financialized-name parcel share | 0.454 | 0.444 | 0.206 |
| Corporate parcel share, diagnostic | 0.453 | 0.452 | 0.205 |
| Combined ownership index | 0.550 | 0.495 | 0.303 |

The broader set of 3,281 current-city hexes with usable ownership and tenure, regardless of completeness of other EWS inputs, yields r = 0.563 for corporate unit share and 0.571 for the index. Weighting primary hexes by residential units yields 0.555 and 0.592; weighting by allocated ACS occupied units yields 0.600 and 0.619. The basic overlap is not specific to equal-hex weighting or the final cluster eligibility screen.

These associations are moderate at hex scale, but the hex comparison alone is insufficient to conclude that ownership adds a largely distinct signal. ACS tenure is observed at block-group scale. Its allocation cannot recover actual within-block-group tenure differences, while appraisal ownership can vary sharply between nearby apartment and single-family parcels.

## Native ACS geography check

The script joins 2025 parcel ownership evidence directly to the native ACS block-group polygons and recomputes ownership shares from parcel-level units and flags. It does not average hex percentages or substitute dominant-block-group labels. Native ACS renter share comes directly from the cached source estimates, with no hex allocation.

To avoid comparing partial EWS fragments with whole-block-group ACS estimates, this check requires at least 99% of block-group area inside the canonical grid, at least 95% of its EWS residential units in current-city hexes, at least 95% observed ownership coverage by both units and parcels, at least 20 observed units, and at least 20 ACS occupied units. This leaves 542 block groups.

| Ownership measure | Pearson r with native ACS renter share | Spearman rho | Linear R-squared |
| --- | ---: | ---: | ---: |
| Corporate unit share | 0.796 | 0.799 | 0.634 |
| Financialized-name parcel share | 0.512 | 0.630 | 0.262 |
| Corporate parcel share | 0.513 | 0.644 | 0.264 |

The corporate-unit association remains about 0.80 when restricting to at least 100 ACS occupied units (538 block groups), restricting current-inventory totals to within 25% of ACS total housing units (324 block groups), or weighting by residential/occupied units. As a geographic-selection check, the 2,207 primary hexes with at least 95% of units in these native-comparison block groups still have a corporate-unit correlation of 0.548. This is not an exactly matched-support experiment, but the higher native association is not readily explained by dropping different peripheral areas alone.

The native check supports substantial overlap between corporate unit share and renter geography at neighborhood scale. Different spatial aggregation, within-block-group heterogeneity, ACS allocation, and sampling/measurement differences all contribute to the contrast with hex correlations. The remaining variation is not automatically an independent displacement signal.

Ownership measures and ACS tenure (`output/ownership_tenure_audit/ownership_vs_acs_tenure.png`)

## Redundancy and implications

Within the primary hex sample, the combined ownership index correlates 0.962 with corporate unit share. The financialized-name parcel share correlates 0.996 with corporate parcel share, though the latter is a diagnostic rather than an additional selected index component. Corporate unit density is algebraically corporate unit share times observed residential-unit density, after accounting for percentage units. It adds concentration/intensity, not evidence of a larger owner portfolio.

A descriptive linear model using renter share alone accounts for 30.3% of the current index's variation. Adding log residential-unit density raises this to 50.5%. These are in-sample descriptive fits, without spatially independent error assumptions or predictive validation. They do not quantify displacement explained or establish the usefulness of the remaining variation.

Recommended interpretation and next steps:

1. Retain the distinction between entity ownership and tenure, while acknowledging their substantial geographic overlap. A label such as **entity-held, non-owner-occupied housing share** is closer to the classifier than **large corporate ownership**. The financialized-name flag should not be interpreted as verified financialization.
2. Test a simpler ownership domain using corporate unit share alone, and compare it with the current three-component index, a tenure substitution, and omission of the ownership domain. Renter share already contributes to demographic vulnerability, so these comparisons can assess how much the clustering depends on repeated tenure-related information. This audit does not refit the clusters.
3. If the substantive mechanism is ownership scale or consolidation, develop an explicit linked-owner portfolio measure or carefully validated ownership-transition measure. The full landlord-mapper linkage approach and BASTA's owner knowledge are relevant, but name matching alone does not establish portfolio size.
4. Inspect high-disagreement properties before treating ownership-minus-tenure differences as new information. ACS and appraisal vintages differ; ownership shares include housing regardless of occupancy; unit counts and ownership flags have error; and tenant location within a block group is not directly observed. Dividing appraisal corporate units by allocated ACS renter counts would not resolve these incompatibilities.

## Reproduction and validation

Run from the repository root:

```sh
Rscript scripts/audits/ownership_tenure.R
```

The audit reads the authoritative `output/part1/measurement/current_measurement.rds`, rather than superseded ownership summaries. It writes only `output/ownership_tenure_audit/`, including correlation tables, descriptive regressions, renter-band profiles, aggregate hex/block-group comparisons, a PNG/PDF figure, and an input-checksum manifest. No owner names or parcel-level personal information are exported by the audit.

Checks confirm unique parcel/block-group assignment, reproduction of all three primary ownership components from the parcel records, agreement of the raw tenure ratio with production `pct_renter`, and unchanged checksums for all inputs. The saved figure was inspected for layout and labeling. Production measurements, classifications, and clusters were not changed.
