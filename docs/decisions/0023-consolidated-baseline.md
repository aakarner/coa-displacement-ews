# 0023. Align the current and retrospective models on the expanded grid

**Accepted December 18, 2026.** The [public map](https://aakarner.github.io/coa-displacement-ews/) uses this specification. See the [three-way comparison](../audits/consolidation.md) for the results.

Decisions [0021](0021-dogs-head-study-boundary.md) and [0022](0022-code-folder-baseline.md) govern geography and City case definitions. Extend both to the paired analysis. Use one reviewed housing inventory for both dates. Preserve the original source dates and court and jurisdiction coverage.

The ownership input is the share of observed homes held in presumed-private portfolios with at least 50 estimated homes. Use reviewed estimates of existing dwellings on qualifying building permits for demolition pressure. Retain permit counts separately. Each eligible filing contributes once, irrespective of prior filings or outcome. [Pooling rationale](../methods/cluster-methodology.md#why-the-eviction-indicator-pools-filings).

Use the eight-cluster, equal-weight solution from the April 2026 split-complaint review. Give one standardized input each to rent, demographic vulnerability, demolition, eviction filings, ownership, amenity openings, structure-condition complaints and property-abatement complaints. Count each distinct City CODE folder once on its opening date. Accept all reporters and all service-request linkage statuses. Each folder contributes only to its City-coded category. Land-use and permitting folders remain available in the ledger and fall outside the two selected measures.

The split identifies two profiles with different relationships to vulnerability, ownership and eviction filings. Both complaint profiles receive the existing Moderate concern tier. Demolition remains High and eviction filings remain Very high. These judgments describe observed conditions at the hex level. Program impact estimation requires a separate outcome and research design.

Refit Lloyd k-means on the full-folder inputs and verify that the frozen centers reproduce the resulting assignments. Reassess names and tiers if the centers change. For the retrospective comparison, fit eight clusters on the common April 2025 sample and freeze its component bounds, standardization and centers for April 2026. Apply descriptive names after examining the historical baseline profiles.

See the [selection diagnostics](../audits/part1-split-311-2026-11.md) from the earlier 311-linked trial and the [corrected full-folder comparison](../audits/all-code-folder-baseline-2026-11.md).
