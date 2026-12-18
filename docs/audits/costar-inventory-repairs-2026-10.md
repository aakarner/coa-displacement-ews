# Reviewed housing inventories, October 23, 2026

An internal comparison suggested three campus inventories needed review.
Public documentation and county account checks supported the following
corrections. Only the reviewed EWS totals enter the model. The licensed
property records and internal overlay remain outside this repository.

## Reviewed inventory totals

| Property | EWS before | Reviewed total | Added units | Cell |
| --- | ---: | ---: | ---: | ---: |
| Bouldin Oaks | 1 | 144 | 143 | 5626 |
| Booker T. Washington | 0 | 216 | 216 | 5108 |
| Monterey Ranch | 750 | 1,072 | 322 | 653 |
| **Total** | **751** | **1,432** | **681** | |

[HACA's Bouldin Oaks page](https://austinha.org/properties/pathways-at-bouldin-oaks/en/)
supports 144 homes. Its [Booker T. Washington page](https://austinha.org/properties/programas-de-formacion-en-booker-t-washington/es/)
supports 216, also documented in the [City-hosted RAD history](https://services.austintexas.gov/edims/document.cfm?id=385942).
[Northland's 2014 acquisition announcement](https://northland.com/one-of-austins-largest-apartments-sold-to-massachusetts-investor/)
identifies Monterey Ranch's 1,072 homes. The local City recycling inventory agrees.

The county footprints and existing accounts were checked for duplicate inventory.
Each corrected campus contains only its corresponding existing operational account.
No new account, owner classification, parcel coordinate, or raw source record is
introduced. Bouldin Oaks and Booker T. Washington had blank improvement fields
and zero reported improvement area in the source. Their resulting one/zero-unit
values were not meaningful apartment inventories. Monterey Ranch used a conservative
750-unit fallback. The explicit Booker allocation allows a verified zero-count
account to receive units. It does not create a general zero-to-one rule.

The three corrections are in `config/costar_inventory_property_reviews.json`.
Their previous totals, membership, evidence hashes, and explicit allocation are
checked before promotion. The original estimation model is retained. This
purposive review does not retrain it on selected discrepancies.

See the [consolidated analysis](consolidation.md#geography-and-inventories)
for the changes in housing counts and eligibility at the hex level.
