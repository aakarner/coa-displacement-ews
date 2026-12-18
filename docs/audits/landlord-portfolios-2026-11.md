# Landlord portfolio size and the Austin EWS clusters

> This audit documents an earlier run. See the [December release comparison](consolidation.md) for the published counts. Files under `output/` are generated locally.

November 27, 2026

The number of homes associated with a landlord and the number of properties it holds give different pictures of ownership scale in Austin. In the 2025 appraisal snapshot, 500 inferred portfolios had at least 100 estimated homes, and 322 of those consisted of one property. A ten-property threshold identified 176 portfolios. Only 42 qualified under both definitions.

## Adopted ownership smoke signal

The current and paired eight-cluster models now use the percentage of observed homes in presumed-private portfolios with at least 50 estimated units. Each portfolio qualifies on its combined holdings across the Austin EWS footprint in Travis, Hays and Williamson, including holdings that span multiple hexes. The numerator excludes public, identified partnership and unresolved holdings. Each hex uses all homes with qualifying ownership evidence as its denominator. The current model uses the latest snapshot. The paired model uses the same observed parcels at both dates and assigns April 2026 hexes using the April 2025 centers and standardization.

| Production sample | Eligible hexes | Default 50+ share | Private 100+ share | Corporate share, all sectors | Different profile vs. 100+ | Different profile vs. corporate share | Different profile vs. previous three-component default |
|---|---:|---:|---:|---:|---:|---:|---:|
| Current April 2026 | 2,694 | 42.8% | 41.6% | 48.8% | 21 | 129 | 158 |
| Paired April 2025 | 2,515 | 44.7% | 43.6% | 50.5% | 19 | 103 | 133 |
| Paired April 2026 | 2,515 | 43.5% | 42.4% | 49.4% | 22 | 102 | 138 |

Shares pool homes across eligible hexes. Profile differences count hexes after matching cluster labels by overlap, with the paired match determined in April 2025. The eligible IDs and the seven other input values match the previous model exactly in all three samples. The 360 current hexes in the large-private-portfolio and vulnerability profile have a mean hex-level portfolio share of 88.1%. Current assignments (`output/part1/baseline_cluster_assignments.csv`) · Model comparison and indicator correlations (`output/landlord_portfolio_review/ownership_default_comparison.csv`) · Alternative shares and matched cluster assignments by hex (`output/landlord_portfolio_review/ownership_default_by_hex.csv`)

Under the default, 919 of 2,515 hexes (36.5%) change profile between the paired dates. The 100-unit fit has 923 movers and the corporate-share fit has 907. Of the 919 default movers, 343 move to a higher concern tier, 304 to a lower tier and 272 between profiles in the same tier. The April 2025 comparison uses a retrospectively assembled filing extract. Paired assignments (`output/part2/clusters/part2_cluster_assignments.csv`) · Concern transitions (`output/part2/interpretation/part2_concern_directions.csv`)

## Public, private and partnership ownership

Restricting the filing-enriched portfolios to presumed-private owners reduces the share of estimated units in portfolios of at least 100 units from **50.4% to 41.6%** on the April 2026 model sample. In the full 2025 appraisal footprint, 469 presumed-private portfolios meet the 100-unit threshold and account for 200,853 estimated homes. The corresponding all-owner figures are 500 portfolios and 246,243 homes. The ten-property threshold picks up 169 private portfolios with 45,335 homes. Sector-specific portfolio sizes (`output/landlord_portfolio_review/sector_portfolios.csv`)

| Parcel classification | 2024 parcels | 2024 estimated units | 2025 parcels | 2025 estimated units |
|---|---:|---:|---:|---:|
| Presumed private | 234,174 | 473,329 | 235,383 | 472,662 |
| Public title or public affiliate, no identified partnership | 1,900 | 13,124 | 1,949 | 20,728 |
| Identified public–private partnership or joint title | 92 | 20,424 | 92 | 20,424 |
| Unresolved | 2,206 | 13,465 | 948 | 6,529 |

The four groups partition the full Austin EWS residential footprint across Travis, Hays and Williamson. Units are estimates from the fixed housing inventory. Presumed private includes individuals, businesses and private nonprofits. We separately preserve evidence about the named titleholder and the project. An agency can hold the land while a private partner holds an interest in the apartments. The public-title category includes housing finance corporations whose project arrangements still need verification. For example, 16 parcels with about 4,613 estimated units in 2025 were held by housing finance corporations based outside the county. Sector totals by county (`output/landlord_portfolio_review/owner_sector_totals.csv`) · Evidence by owner rule (`output/landlord_portfolio_review/owner_sector_evidence.csv`)

We matched 92 of the 152 Travis County projects in the UT Housing Policy Clinic and BASTA inventory to eligible EWS parcels in 2024. Of these, 83 had a recorded public title and **nine had names otherwise classified as private**. Addresses and owner records carried 89 matches into 2025. Dated agency records confirmed the other three, including Retreat at North Bluff after the appraisal situs changed from 6216 to 6212 Crow Lane. The other 60 projects have no confirmed parcel match under these rules. The list describes locally sponsored projects as of mid-2024. It supplies no independent inventory for Hays or Williamson or for partnerships formed later. These counts measure documented exposure within the EWS footprint. [UT Housing Policy Clinic and BASTA study, Appendix 2](https://law.utexas.edu/wp-content/uploads/sites/11/2025/12/2025-Univ-of-Texas-Housing-Policy-Clinic_Tax-Exempt-Private-Partnership-Properties.pdf) · Project-by-project match review (`output/landlord_portfolio_review/partnership_site_review.csv`) · [AHFC resolution for Retreat at North Bluff](https://services.austintexas.gov/edims/document.cfm?id=445999)

### How much the sector distinction changes the clusters

Each row compares the same ownership measure before and after restricting the numerator to presumed-private holdings. The portfolio rows use the filing-enriched method. We rebuilt the graph separately within each sector so a common public agency cannot connect otherwise distinct private portfolios. Each model keeps its original observed-unit denominator and the same seven other cluster inputs. The shares shown here pool observed units across the current model’s 2,694 eligible hexes.

| Ownership input | Current share, all owners | Current share, private | Current hexes reassigned (2,694) | Paired April 2025 hexes reassigned (2,515) | Paired April 2026 hexes reassigned (2,515) |
|---|---:|---:|---:|---:|---:|
| Corporate unit share | 48.8% | 46.0% | 46 (1.7%) | 37 (1.5%) | 45 (1.8%) |
| Portfolios with at least 10 properties | 15.7% | 9.4% | 155 (5.8%) | 207 (8.2%) | 163 (6.5%) |
| Portfolios with at least 100 units | 50.4% | 41.6% | 111 (4.1%) | 96 (3.8%) | 95 (3.8%) |

With the sector distinction applied to both measures, the 100-unit portfolio share correlates at 0.90 with private corporate share across current hexes. Their cluster assignments differ in 108 hexes (4.0%). For ten properties, the correlation is 0.42 and 405 assignments differ (15.0%). The private 100-unit fit identifies 923 hexes that change cluster between the two paired dates, compared with 909 under the all-owner 100-unit fit. Of those, 44 begin moving and 30 cease moving. These comparisons use the EWS specification in place before adoption of the 50-unit signal. Current map of the effect of the sector split (`output/landlord_portfolio_review/private_cluster_changes.png`) · Current and paired model comparisons (`output/landlord_portfolio_review/cluster_comparison.csv`) · Per-hex indicators (`output/landlord_portfolio_review/hex_indicators.csv`)

## Is 50 or 100 units a better threshold?

Corporate ownership is a smoke signal in the EWS. Corporate share measures how many homes in a neighborhood have a recorded corporate owner. Portfolio size measures how many homes are held by owners with substantial local holdings. A corporate owner with 12 units contributes to corporate share. An inferred private portfolio with 60 units qualifies for the 50-unit scale measure whether those homes occupy one building or several. The two measures are compared as alternative inputs to the ownership domain. [EWS cluster methodology](../methods/cluster-methodology.md)

The EWS uses **50 estimated units** as the working cutoff and 100 as a sensitivity check. In the 2025 filing-enriched reconstruction, just 555 of 7,334 linked private portfolios (7.6%) reached 50 units. Together they held 89.5% of the 231,317 estimated homes assigned to private portfolios. The median portfolio had two units. Giving each linked home equal weight puts the median portfolio size at 412 units. These estimates cover holdings observed on the Austin EWS footprint. The Terner Center also used 50 or more units as the largest **owner portfolio** category in its national survey of owners and managers of 5–49-unit multifamily properties. Distribution by size band (`output/landlord_portfolio_review/private_portfolio_size_bands.csv`) · [Terner Center study](https://ternercenter.berkeley.edu/wp-content/uploads/2024/01/Ownership-and-Management-of-Small-Multifamily-Rental-Properties-January-2024-Final.pdf)

| Minimum estimated units | Qualifying portfolios, 2024 | Qualifying portfolios, 2025 | Estimated homes in qualifying portfolios, 2025 | Share of linked private homes, 2025 | Share of observed homes, April 2026 model | Current hexes reassigned vs. 100 units |
|---|---:|---:|---:|---:|---:|---:|
| 25 | 728 | 709 | 212,518 | 91.9% | 43.9% | 67 |
| 50 | 569 | 555 | 206,969 | 89.5% | 42.8% | 21 |
| 75 | 515 | 502 | 203,702 | 88.1% | 42.2% | 16 |
| 100 | 479 | 469 | 200,853 | 86.8% | 41.6% | 0 |
| 250 | 303 | 293 | 171,021 | 73.9% | 35.5% | 102 |

Moving from 100 to 50 adds **86 portfolios and 6,116 estimated homes** in 2025. Thirty-five of the portfolios were single-property holdings and 51 spanned multiple properties. Seventy-two of the 86 included at least one parcel with a corporate ownership signal. In 2024 the same change added 90 portfolios and 6,410 homes. Using the appraisal-only method added 96 portfolios and 6,837 homes in 2025. The sector and county linkage limitations described above apply to each cutoff. Portfolio size distribution figure (`output/landlord_portfolio_review/private_portfolio_unit_distribution.png`) · Full threshold results (`output/landlord_portfolio_review/private_unit_thresholds.csv`)

The April 2026 model includes about 5,301 of the additional 6,116 homes, raising its pooled indicator by 1.19 percentage points. The increase reaches 5 percentage points in 100 of the 2,694 eligible hexes. Twenty-one current cluster assignments change (0.8%). On the 2,515 common hexes, 19 April 2025 assignments and 22 April 2026 assignments change. The private 50-unit and 100-unit indicators correlate at 0.985 across current hexes. A 50-unit threshold therefore captures an additional group of owners with a small overall effect on cluster membership and a measurable local effect on exposure. The 100-unit version provides a stricter sensitivity. Corporate form can be analyzed separately from the scale of these portfolios. Hex indicators (`output/landlord_portfolio_review/hex_indicators.csv`) · Model comparisons (`output/landlord_portfolio_review/cluster_comparison.csv`)

## Portfolio inventory

The reconstruction applies one version of Open Austin’s matching rules to both years. It uses the same 238,372 positive-unit residential parcels across the Austin EWS footprint in Travis, Hays and Williamson. The counts describe holdings observed within this geography. Links can cross county boundaries. Reviewed housing units enter once per parcel. An inferred group can include public agencies and private entities.

| Appraisal year | Inferred portfolios | Linked properties | Estimated units on linked properties | Median properties / units | Groups with 10+ properties | Groups with 100+ units | Cross-county groups |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2024 | 7,249 | 18,309 | 275,089 | 1 / 2 | 193 | 512 | 154 |
| 2025 | 7,379 | 17,972 | 276,957 | 1 / 2 | 176 | 500 | 158 |

In 2025, the 10-property groups accounted for 79,072 estimated homes, and the 100-unit groups accounted for 246,243. The group linking AH4R Properties LLC, AH4R I TX LLC and other American Homes 4 Rent names had 48 local properties and 48 estimated units. It qualified under the property threshold alone. The biggest group by property count had 1,500 parcels, all recorded as City of Austin. The biggest group by homes had 141 properties and an estimated 19,261 units and included numerous Housing Authority of the City of Austin records. Those totals describe the linked component. Its records include other named entities. Portfolio-size distribution (`output/landlord_portfolio_review/portfolio_sizes.png`) · Portfolio inventory (`output/landlord_portfolio_review/portfolio_sizes.csv`) · Largest groups and recorded entities (`output/landlord_portfolio_review/largest_group_entities.csv`)

## Cluster comparison

Each model uses the same seven other inputs, eligible hexes, and eight-cluster fitting procedure. The corporate-share benchmark uses the percentage of observed housing units classified as corporate. The portfolio alternatives use the percentage of those same housing units associated with a qualifying group. The current model is fitted on April 2026 data. The paired comparison fits the April 2025 model and uses its standardization and centers at both dates. Each paired alignment to the benchmark is fixed in April 2025.

| Ownership input | Current April 2026 hexes differing from corporate share (2,694) | Paired April 2025 hexes differing (2,515) | Paired April 2026 hexes differing (2,515) | Hexes moving between paired dates |
|---|---:|---:|---:|---:|
| Corporate unit share | 0 | 0 | 0 | 907 |
| Share in portfolios with 10+ properties | 415 (15.4%) | 357 (14.2%) | 372 (14.8%) | 956 |
| Share in portfolios with 100+ units | 124 (4.6%) | 130 (5.2%) | 126 (5.0%) | 909 |
| 10+ properties, excluding the two identified public groups | 407 (15.1%) | 341 (13.6%) | 351 (14.0%) | 970 |
| 100+ units, excluding the two identified public groups | 89 (3.3%) | 105 (4.2%) | 103 (4.1%) | 915 |
| Previous three-component ownership index | 93 (3.5%) | 96 (3.8%) | 90 (3.6%) | 925 |

For the current fit, the 100-unit indicator correlated at 0.82 with corporate share across hexes, compared with 0.35 for the ten-property indicator. The current adjusted Rand indices against the corporate-share partition were 0.89 and 0.71, respectively. Of the 124 current assignment changes under the 100-unit definition, 51 moved from the lower-pressure group to the group corresponding to corporate ownership and vulnerability, and 28 made the reverse move. Removing the two public groups changed 39 assignments relative to the all-owner 100-unit fit. That sensitivity holds the denominator fixed. Other public or subsidized holdings may remain. Cluster comparison (`output/landlord_portfolio_review/cluster_comparison.csv`) · Current map (`output/landlord_portfolio_review/current_cluster_changes.png`) · Profile transitions (`output/landlord_portfolio_review/profile_transitions.csv`)

The near-equal temporal mover totals for corporate share (907) and the 100-unit model (909) conceal some turnover in which hexes moved. The 100-unit model adds 46 movers and drops 44. Relative to the previous three-component index, the 100-unit and ten-property specifications change 153 and 395 current assignments, respectively. Paired movements (`output/landlord_portfolio_review/paired_movement.csv`)

## Evidence and interpretation

- **Annual filings.** The two runs independently link annual appraisal owner rows using a pinned upstream rule set. Archived officer, registered-agent and business fields enrich the appraisal records. Open Austin’s earlier group assignments are used only for a check. Of the 92,646 property pairs linked in its 2025 export on the matched Travis comparison sample, 81,068 were also linked here. The reconstruction linked 199,373 pairs in that sample. Differences in the graph, study footprint and inputs affect estimated common ownership.
- **County coverage.** In 2025, 8,212 of 16,439 screened Travis parcels had matched filing information, as did 102 of 706 screened Williamson parcels and zero of one screened Hays parcel. Williamson’s 102 filing matches covered about 102 of the 16,399 screened units. Appraisal name and address evidence also establishes links. The separate appraisal-only 100-unit fit changed 27 current assignments compared with the filing-enriched fit. A stable map cannot validate individual owner links. County coverage (`output/landlord_portfolio_review/county_coverage.csv`) · Linkage cross-check (`output/landlord_portfolio_review/archived_assignment_check.csv`)
- **Time and use.** The 2024 filing extract was posted in October 2025, after the first April cutoff. Both runs use the fixed reviewed EWS unit inventory. Changes in reconstructed portfolios can reflect changes in available evidence. The share of homes in large portfolios is informative about the scale of ownership residents encounter. The sector-specific estimates above use documented title and partnership evidence to measure exposure to large presumed-private portfolios. [2024 source](https://drive.google.com/file/d/1Rbnqb22LlxqY2kSAE8XS5_Yu-2WoSfkg/view) · [2025 source](https://drive.google.com/file/d/1D9X09gCrdxXIkblRNtIGkp5Yeu5Kt7dM/view) · [Reproduction instructions](../../scripts/reviews/landlord_portfolios/README.md)
