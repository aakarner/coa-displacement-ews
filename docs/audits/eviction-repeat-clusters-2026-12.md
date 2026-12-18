# How separating repeat filings changes Austin’s eviction cluster

> This audit documents an earlier run. See the [December release comparison](consolidation.md) for the published counts. Files under `output/` are generated locally.

The April 2026 all-filings cluster contains 109 hexes. When three filing categories share eviction’s previous weight, the group with the highest mean filing rate contains 90 hexes and retains 12 of the original 109. Its strongest feature is structure-condition complaints. When each filing category receives a full feature’s weight, a distinct high-filing profile emerges and retains 70 of the original 109. These are comparisons of methods on the same filings.

## Filings and weights

The current eligible sample contains 10,742 recent filings. Of these, 1,698 had an earlier exact match within 365 days, 7,047 were linkable with no observed prior match, and 1,997 had ambiguous or insufficient identifiers. Exact matches require the same county, normalized named defendant, and street address with a numbered unit. The flag attaches to the subsequent filing. A first filing can later recur. A building address alone cannot distinguish households, and same-day cases alone cannot establish a prior filing. A missing unit can also leave a single-family filing ambiguous. This classification measures observed recurrence and completeness of identifying information.

Each eligible, geographically assigned case contributes once regardless of case status. The production rules for geographic assignment and source coverage still apply. The three counts reconcile to the production total by hex in both the recent and preceding 12-month windows at both cutoffs. The current sample draws on Travis JP1–5 and Williamson JP1. The three count series (`output/eviction_repeat_clusters/filing_counts_by_hex.csv`) preserve missing coverage as missing and observed zero as zero.

For each type we score the recent filing rate per 100 residential units and its signed change from the preceding 12 months. We average those two scores using the production clipping rules, calibrated separately for each type. The main refit gives the three standardized indices one third of a feature’s squared-distance weight apiece. Equal weighting here applies to the three series, which differ greatly in frequency. This preserves eviction’s total standardized variance in the fit while allowing the mix of filing types to matter. The alternative gives each series the same weight as another EWS input. All other inputs, eligible hexes and the eight-cluster specification are fixed.

The current model uses April 2026 scaling. The paired analysis estimates component bounds, standardization and cluster centers in April 2025, then assigns April 2026 hexes using those definitions. A supplementary April 2026 refit updates centers only. Recombining the three filing types reproduced the all-filings index on every eligible hex. We also verified the baseline assignments against the saved models for all four comparisons.

## Geographic overlap

The table compares the old eviction cluster to the split cluster with the highest mean total filing rate per hex. For fixed 2026 we follow the highest-rate 2025 cluster forward. It also has the highest observed 2026 rate under each weighting. All-cluster agreement uses a separate one-to-one maximum-overlap labeling, learned in 2025 for the paired analysis. That correspondence can attach the old eviction label to a group with few filings. Group rates and the other cluster characteristics determine the substantive interpretation.

| Sample | Old size | Shared eviction weight, size (retained) | Full weight each, size (retained) |
|---|---:|---:|---:|
| Current April 2026 | 109 | 90 (12) | 100 (70) |
| Paired April 2025 | 120 | 123 (20) | 111 (69) |
| Paired April 2026, fixed centers | 104 | 127 (14) | 105 (66) |
| Paired April 2026, refit centers | 106 | 105 (6) | 103 (63) |

In the main current refit, 97 hexes leave the highest-rate group and 78 enter. Its mean filing rate is 7.63 per 100 homes, compared with 13.78 in the old eviction cluster. It leads the split groups in both detected repeats and filings with no prior match. Structure-condition complaints average 3.94 standard deviations above the current sample mean in this group. Of the 109 original eviction hexes, 52 now fall in the large-private-portfolio group, 31 in the group aligned with lower pressure and 12 in the structure-condition group. The separate full-weight refit yields a highest-rate group averaging 14.38 filings per 100 homes. Its detected-repeat index averages more than 3.8 standard deviations above the current mean.

With the shared weight, six Slaughter Creek hexes leave and none enter. Riverside retains its original hex and gains six. North Lamar Rundberg retains two, loses four and gains seven. Across all eight profiles, 705 of 2,694 current hexes change their overlap-aligned assignment. On the 2,515 paired hexes, 919 change profile from 2025 to 2026 using all filings and 954 change using separate types. Of these, 700 change under both methods. The map (`output/eviction_repeat_clusters/eviction_cluster_shift.png`), neighborhood counts (`output/eviction_repeat_clusters/neighborhood_comparison.csv`) and hex-level comparisons (`output/eviction_repeat_clusters/assignments_by_hex.csv`) show where the differences occur.

## Reproduction

From the repository root, run these commands in order.

```sh
python3 -B scripts/audits/eviction_repeat_windows.py
Rscript scripts/reviews/compare_eviction_repeat_clusters.R
Rscript scripts/reviews/compare_eviction_repeat_clusters.R --full-weight
Rscript scripts/reviews/map_eviction_repeat_clusters.R
```

The primary results (`output/eviction_repeat_clusters/cluster_comparison.csv`) and alternative results (`output/eviction_repeat_clusters/full_weight/cluster_comparison.csv`) include departures, entries, Jaccard overlap and adjusted Rand agreement. Outputs are aggregate, and production cluster files and public map inputs remain separate.
