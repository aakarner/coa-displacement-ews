# Run from the repository root with the shared Open Austin exports as arguments:
# Rscript scripts/reviews/compare_landlord_mapper_portfolios.R \
#   /path/to/owners_info_total.csv /path/to/owners_data_total_reduced.csv
# Without exports this prints only the appraisal-account baseline.
suppressPackageStartupMessages(library(dplyr))

snapshots <- readRDS("output/part2/ownership/parcel_ownership_snapshots.rds")
stopifnot(!anyDuplicated(snapshots[c("tax_year", "parcel_id")]))
corporate <- snapshots |>
  filter(support_status == "inside_hex_grid", residential_units > 0, is_corporate_owned) |>
  mutate(single_owner_id = n_owner_rows == 1L & !is.na(owner_ids) &
           nzchar(trimws(owner_ids)) & !grepl(";", owner_ids))

# The appraisal districts issue their own identifiers. A match within one
# district establishes a recorded account, which can still be one of many
# entities controlled by the same landlord.
holdings <- corporate |>
  filter(single_owner_id) |>
  group_by(tax_year, source_county, owner_ids) |>
  summarise(parcels = n(), units = sum(residential_units), .groups = "drop")

coverage <- corporate |>
  group_by(tax_year) |>
  summarise(corporate_parcels = n(), parcels_with_single_id = sum(single_owner_id), .groups = "drop")
scale_summary <- holdings |>
  group_by(tax_year) |>
  summarise(owner_ids = n(), linked_parcels = sum(parcels),
            multiple_parcel_ids = sum(parcels > 1),
            parcels_under_multiple_parcel_ids = sum(parcels[parcels > 1]),
            single_parcel_ids_with_at_least_100_units = sum(parcels == 1 & units >= 100),
            .groups = "drop") |>
  inner_join(coverage, by = "tax_year", relationship = "one-to-one")
stopifnot(all(scale_summary$linked_parcels == scale_summary$parcels_with_single_id))
print(scale_summary, width = Inf)

# Compare sets of recorded owner IDs so that joint owners can appear in
# different orders. An incomplete identifier set cannot confirm an assignment.
owner_key <- function(ids) {
  if (anyNA(ids) || any(!nzchar(trimws(ids)))) return(NA_character_)
  paste(sort(unique(trimws(ids))), collapse = ";")
}

review_export <- function(path) {
  fields <- c("situs_year", "situs_pID", "group_assign", "owner_ID")
  records <- readr::read_csv(path, col_select = all_of(fields),
                             col_types = readr::cols(.default = readr::col_character()),
                             progress = FALSE)
  years <- unique(na.omit(records$situs_year))
  stopifnot(length(years) == 1L, years %in% as.character(corporate$tax_year))
  assignments <- records |>
    filter(situs_year == years, !is.na(situs_pID), !is.na(group_assign)) |>
    distinct(situs_pID, group_assign, owner_ID)
  parcel_groups <- assignments |>
    group_by(parcel_id = situs_pID) |>
    summarise(n_groups = n_distinct(group_assign), group_id = first(group_assign),
              export_owner_ids = owner_key(owner_ID), .groups = "drop")

  # These exports use bare Travis appraisal IDs. Other districts have their
  # own account namespaces. county_fips in the exports is a geocoding result.
  matched <- corporate |>
    filter(tax_year == as.integer(years), source_county == "Travis") |>
    left_join(parcel_groups, by = "parcel_id", relationship = "one-to-one") |>
    mutate(ews_owner_ids = vapply(strsplit(owner_ids, ";", fixed = TRUE),
                                  owner_key, character(1), USE.NAMES = FALSE),
           verified = coalesce(n_groups == 1L & ews_owner_ids == export_owner_ids, FALSE))
  coverage <- matched |>
    summarise(year = as.integer(years), travis_corporate_parcels = n(),
              parcels_with_one_group = sum(n_groups == 1L, na.rm = TRUE),
              owner_confirmed_parcels = sum(verified),
              confirmed_parcel_pct = 100 * mean(verified),
              corporate_units = sum(residential_units),
              owner_confirmed_units = sum(residential_units[verified]),
              confirmed_unit_pct = 100 * owner_confirmed_units / corporate_units)

  portfolios <- matched |>
    filter(verified) |>
    group_by(group_id) |>
    summarise(parcels = n(), units = sum(residential_units),
              single_owner_accounts = n_distinct(ews_owner_ids[single_owner_id]), .groups = "drop")
  stopifnot(sum(portfolios$parcels) == coverage$owner_confirmed_parcels,
            isTRUE(all.equal(sum(portfolios$units), coverage$owner_confirmed_units)))
  cat("\n", basename(path), "\n", sep = "")
  print(coverage, width = Inf)
  print(summarise(portfolios, matched_groups = n(),
                  groups_combining_multiple_single_owner_accounts = sum(single_owner_accounts > 1L),
                  parcels_in_those_groups = sum(parcels[single_owner_accounts > 1L])),
        width = Inf)
  select(filter(matched, verified), tax_year, parcel_id, ews_owner_ids, group_id)
}

exports <- lapply(commandArgs(trailingOnly = TRUE), review_export)
if (length(exports) == 2L) {
  # Group numbers can be reassigned. Compare membership among the same
  # parcels with the same recorded owner set in both years.
  stopifnot(length(unique(c(exports[[1]]$tax_year, exports[[2]]$tax_year))) == 2L)
  stable <- inner_join(exports[[1]], exports[[2]], by = c("parcel_id", "ews_owner_ids"),
                       suffix = c("_a", "_b"), relationship = "one-to-one") |>
    add_count(group_id_a, name = "size_a") |>
    add_count(group_id_b, name = "size_b") |>
    add_count(group_id_a, group_id_b, name = "shared")
  print(summarise(stable, same_recorded_owners = n(),
                  parcels_with_changed_peer_membership = sum(shared < size_a | shared < size_b),
                  parcels_with_larger_peer_group_in_second_export = sum(size_b > size_a)),
        width = Inf)
}
