# North Bluff Estates / cell 6894 residential repair

Date: October 8, 2026. **Status: promoted and rebuilt in production.** See the
[completed rebuild report](north-bluff-production-rebuild-2026-10.md): cell 6894
now has 304 units, a rate of 1.64 filings per 100 units, and display cluster 1
(Lower Measured Pressure). It is excluded from Part 2 for insufficient historical
ownership support. The evidence and staging comparison below preserve the
pre-rebuild findings.

## Finding

Before the repair, cell 6894 had 33 residential units and five accepted filings during
April 2, 2025–April 1, 2026. The park filings carry a shared property
location. The point does not identify individual dwellings.
The existing property crosswalk cannot associate them with a residential
account. None of the park's 271 active 2025 manufactured-home accounts, nor its
land account 575351, is in the promoted residential inventory. The denominator
therefore includes nearby homes while omitting the park that produced the filings.

This escaped the below-20-unit triage because the cell already had 33 other
homes. Clearing that threshold does not establish that a denominator is complete.

## Evidence and adopted repair

- The [TCAD 2025 Special Export, supplement 1 dated July 20, 2025](https://traviscad.org/wp-content/largefiles/2025%20Special%20export%20Supp%201%2007202025.zip)
  contains 271 active MH/M1 accounts under park code M00065. Each has a unique
  serial and space after normalizing source punctuation. Serial comparisons use
  the retained countywide M1 extract, not just this park. Two serials use `SN1-`
  syntax, which is recognized explicitly. No duplicate account/serial/space is
  promoted. Home counts do not establish occupancy.
- The City's [address-point layer](https://awgisadaptor.austintexas.gov/awgisago/rest/services/AGO/Address_Points_with_SubAddresses/MapServer/0)
  and [subaddress table](https://awgisadaptor.austintexas.gov/awgisago/rest/services/AGO/Address_Points_with_SubAddresses/MapServer/1),
  retrieved October 8, register 274 current unit addresses. Each accepted account
  matches one unit; county space `19A` matches City `19-A`. Spaces 38, 204 and 243
  have no matching account in this inventory and do not add units. These live
  records corroborate identity; the adopted count is grounded in 2025 accounts.
- Parent account 575351 has geographic ID 0423060239, matching the City's unit
  records. It is the park land account (F1), not an extra dwelling. The retained
  county polygon is wholly inside the adopted April 2026 full-purpose City
  boundary. Its area intersects cells 6786 (6.41%), 6894 (75.19%) and 6904 (18.41%).
- The [operator identifies North Bluff Estates](https://rhphomesforrent.com/communities/northbluffestates).
  This corroborates the park/address identity; no advertised capacity is used
  to set the count.

Add each of the 271 supported homes once. Use the point on surface of the
verified park parcel
as the shared analytical reference in cell 6894. This extends the existing
reviewed park-reference convention. It is **not** an assertion that all dwellings
physically lie in 6894: individual lot coordinates are unavailable from these
sources, and area-weighting is not evidence of dwelling locations.

The narrow address review links accepted park filings to the
same park reference and denominator. It handles lot/unit/trailer/# syntax,
excludes the separate utility address, and retains county, City and
court safeguards. Original ambiguous/excluded cases remain excluded. Raw source
addresses and coordinates are preserved.

Each home retains independently classified 2025 ownership; none inherits the
park landlord's ownership. 226 homes have supported 2024 ownership and 45 do
not. Missing historical ownership remains unknown.

## Measured staging effects

| Measure | Pre-repair production | Staged repair |
| --- | ---: | ---: |
| Residential units in cell 6894 | 33 | 304 |
| Recent accepted filings | 5 | 5 |
| Recent filings per 100 units | 15.15 | 1.64 |
| Recent filings with verified park links | 0 | 5 |

The full paired case ledger gains 18 verified park links, including the five
recent filings. **Every case's assignment status and assigned cell is unchanged.**
All existing parcel fields, counts and coordinates are unchanged. The only unit
increase is 271 newly supported homes at the reviewed reference.

The 45 unknown 2024 ownership records imply joint support of 259/304 = 85.2%,
assuming the existing 33 supported homes, below Part 2's 95% threshold. This can
remove the cell from the paired common sample; missing history must not be
fabricated to retain eligibility. The completed rebuild confirms this paired exclusion. Cell 6894 remains
eligible for Part 1, with an eviction index of 31.54 and a Lower Measured
Pressure / Low profile. The previous Eviction-Filing Concentration / Very high
label describes the unrepaired version.

## Implementation and checks

`config/north_bluff_property_reviews.json` contains the home reviews and pinned
evidence manifest. `R/reviewed_unit_properties.R` loads it with the existing
review bundles, so the existing `{targets}` input manifest invalidates unit,
ACS, ownership, eviction and 311 dependencies. The ownership preparation helper
now accepts a review-directory argument and keeps its original default.
`config/eviction_property_address_reviews.json` supplies the park address link.

Local evidence is retained under
`data/reviewed_unit_properties/north_bluff_20261008/`, including county-source
provenance, retained accounts, parcel geometry, City responses, and private
source-year ownership. Existing ignore rules keep this evidence out of Git.
Reproduction requires that bundle and the ordinary source caches.

Restore the [December review files](../../data/README.md#reviewed-inputs-for-the-december-2026-release) for the current analysis. The following staging checks use the archived pre-repair endpoint.

```sh
Rscript scripts/audits/north_bluff_repair.R
Rscript scripts/data/build_eviction_property_geography.R tmp/north_bluff_20261008/geography tmp/north_bluff_20261008/staged_promoted.rds
Rscript scripts/audits/north_bluff_replay.R
Rscript tests/test_north_bluff_review.R
Rscript tests/test_reviewed_property_addresses.R
Rscript tests/test_reviewed_unit_pipeline.R
```

Checks pass for source identity, no duplicated units, all previous parcel fields
unchanged, parcel/City/cell containment, address negative controls, alias drift
rejection, all case assignments conserved, source-year ownership, and downstream
target dependencies. Input hashes verify that staging leaves production units,
case ledger, measurements, clusters and site unchanged. Row-level staging outputs
and the aggregate `summary.json` remain under `tmp/north_bluff_20261008/`.

The subsequent production run promoted the unit surface, rebuilt dependent
measurements, refitted both cluster analyses and refreshed maps. All 51 test
scripts passed; see the linked completed rebuild report for final results.
