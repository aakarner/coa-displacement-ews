# Historical 311 Code complaints

**Historical 311-linkage analysis.** The [corrected baseline and transition comparison](all-code-folder-baseline-2026-11.md) uses the complete City folder export regardless of reporter or service-request number.

## Primary measure using the revised City export (November 20, 2026)

Include investigator-reported requests in both the structure-condition and property-abatement counts. The intended measure includes enforcement activity experienced at properties, including activity associated with the Repeat Offender Program. Use the City's v2 complaint category and count each distinct Code Officer request once. The original workbook and text-classifier audit below describe the earlier export.

Run `Rscript scripts/audits/code_folder_history_v2.R` to build `output/311_code_history_v2_calls.csv`. It covers the existing 311 request extract from October 1, 2016 through October 8, 2026. For the 251,188 requests linked to at least one v2 folder, 14,828 have an investigator reporter, 10,416 have an affirmative program flag, and 998 have both. A positive indicator on any linked folder carries through to the request. A negative indicator requires known negative values on every linked folder. Blank values remain unknown. The file also retains the 858 unlinked requests.

Program status is missing on all but one matched request through 2018 and on 11,545 of the 30,951 matched requests in 2019. From 2020 through the end of the extract it is populated on all but one matched request. Use the full series for complaint categories and account for this change in coverage when examining the program flag. Across the entire v2 export, 7,740 program-flagged cases lack a service-request number. These belong in a case- or property-based analysis of program activity. Adding them directly to 311 counts would mix cases and requests.

## Original workbook audit (November 4, 2026)

The city extract contains 306,624 distinct CC folders opened between October 1, 2016 and October 8, 2026. Both endpoint years are partial. The extract includes enforcement activity such as periodic inspections, sometimes with separate folders for buildings on a single property. Its row count measures folders. For a measure of public requests, the analysis starts with each distinct Austin 311 request under the three configured Request Code Officer intake names. All outputs are research files under `output/311_code_history_*`.

## Findings for the displacement analysis

82,473 folders linked to a published category by unique address and day. Of these, 68,719 also linked to a selected Code Officer request and supplied examples for the final model. The request-level file covers 252,046 distinct 311 IDs. Annual calls use the 311 creation date.

| Period | All requests | One category assigned | Structure condition | Property abatement |
| --- | ---: | ---: | ---: | ---: |
| October 2016–July 2023 | 178,148 | 45,420 (25.5%) | 4,586 | 36,694 |
| August 2023–October 8, 2026 | 73,898 | 72,497 (98.1%) | 18,657 | 33,857 |

In the earlier period 59,985 requests had no folder or public case link and 72,743 linked requests lacked a confident label. Just 258 of the 45,420 resolved calls had a direct portal category. In the August 2023–December 2024 temporal test (28,097 matched, labeled folders), precision was 95.4% for structure condition and 93.0% for property abatement. Recall, counting abstentions as misses, was 42.6% and 45.7%. Only 148 matched, labeled folders were available for testing before August 2023. These sparse historical labels do not establish representative performance in that era.

Use the two request rates side by side in the same lagged model, with the same residential geography, housing-unit denominator and observation window. Use property abatement as the narrow nuisance definition. Keep land use and permitting separate unless a broader definition is specified. Use the directly coded recent period for the primary estimates. For the historical sensitivity, track the unresolved share by period and geography and review a stratified sample before interpreting differences in rates or coefficients. Counts measure reported concerns, and model coefficients measure conditional associations with the outcome.

## Linkage

The workbook supplies an internal folder identifier, address, opening time and narrative. Its nine columns omit the public case and 311 request numbers. A folder receives a portal label when its full folder name/address and opening day uniquely identify one row in each source (case and whitespace normalized, unit information retained). Cases repeated across portal snapshots are deduplicated by public case ID, preferring the November download. The August project snapshot preserves 6,470 cases absent from the newer extract. Either snapshot's published service-request number can then identify a selected 311 request directly, even when the corresponding workbook folder could not be linked.

For folders lacking a matched portal case, the analysis accepts a unique address match to a selected 311 request created within 15 minutes before the folder opened. It tests both workbook address fields and standardizes street suffixes. Some older dates show a consistent one-hour offset. The shifted window is enabled only on days with at least five unique same-address/day reference pairs, at least 80% of which show a folder time 45–60 minutes earlier than intake. Multiple candidates on either side are excluded. A predicted link cannot displace a published request number. Call and folder files distinguish shifted links. The linkage validation table compares this address/time procedure against service-request numbers from the independent case match. Historical validation is particularly thin for shifted links (13 agreements, 0 disagreements among pairs with known IDs).

## Coding

The four outcomes are the City's published structure condition, property abatement, land use and work without permit categories. The text model estimates the City's coding practice from workbook narratives attached to matched Code Officer requests. Its inputs are distinct alphabetic words appearing in at least ten training narratives. A multinomial elastic-net regression uses these word indicators, with alpha 0.5 and lambda 0.001. It requires at least two recognized words and a top score of 0.80. Blank, generic and explicitly pandemic-related descriptions are left unresolved when there is no linked portal label. The score is a model output and has not been calibrated as a historical probability.

For the temporal test, the model learned from January 2025 through October 2026 and predicted the portal labels on earlier dated folders. The final predictions use all eligible labeled dates. Repeated templates may occur across years, as they will in an actual backfill. The validation file provides the full confusion counts, including abstentions. The template file shows how frequently each portal code occurred for common verbatim descriptions after whitespace normalization.

## Files and reproduction

Run from the EWS repository root with Python 3, then R with readxl, data.table, stringi, Matrix and glmnet installed. The R script also reads the project's archived August 2026 public case snapshot in `data/raw_311`.

```sh
python3 scripts/audits/fetch_code_folder_overlap.py
Rscript scripts/audits/code_folder_history.R /path/to/CC_Folders_2016_2026.xlsx
```

- `calls.csv` (prefix `311_code_history_`) contains one row per selected request, including its ID, creation time, coordinates when available, category, label source and linkage method. Multiple portal cases with different categories yield a mixed request. An unlinked request and a linked but unclassifiable narrative have distinct source values.
- `folders.csv` keeps one row per workbook folder, including non-311 and unlinked folders. The folder ID joins back to the original narrative. Text predictions on folders without established Code Officer intake fall outside the validated call population.
- `annual.csv`, `validation.csv`, `link_validation.csv` and `templates.csv` report call counts, classification performance, linkage checks and common phrase mappings.
- `blinded_review.csv` gives the original worksheet row and folder ID for a historical sample without displaying the predicted code. It samples up to 25 linked requests per predicted category (including unresolved) in each of two periods, 2016–2019 and January 2020–July 2023. Use stratum weights for population estimates. This sample assesses interpretation among linked calls. Assess missing links separately.

The source series are the [Austin Code Complaint Cases](https://data.austintexas.gov/d/6wtj-zbtb) and [Austin 311 Public Data](https://data.austintexas.gov/d/xwdj-i9he). The same catalog IDs are used in the download script.
