# A dated run's before/after evidence remains valid; it does not permanently
# lock a different stage's outputs against an approved subsequent rebuild.
# Generated current Part1 products are released by decision 0013.
# Decision 0014 also authorizes rebuilding the annual eviction proxy.
current_preservation_entries <- function(entries) {
  # Older inventories stored absolute paths from the checkout that created them.
  # Verify their recorded hashes against this checkout's copies of those files.
  entries$path <- sub(paste0(normalizePath("."), "/"), "", entries$path, fixed = TRUE)
  entries$path <- sub("^.*/coa-displacement-ews/", "", entries$path)
  model_path <- "output/part1/baseline_cluster_model.rds"
  if (!file.exists(model_path)) return(entries)
  model <- readRDS(model_path)
  if (!identical(model$measurement_version, "complete-components-v2")) return(entries)
  stopifnot(file.exists("docs/decisions/0013-harmonized-measurement.md"),
    identical(model$measurement_scope, "single_cutoff_current_sample"),
    identical(model$measurement_manifest_sha256,
      digest::digest(file="output/part1/measurement/current_measurement_manifest.json",algo="sha256")),
    identical(model$interpretation$centroids_sha256,digest::digest(model$centroids,algo="sha256")),
    identical(model$interpretation$labels_sha256,digest::digest(file="config/amenity_cluster_labels.csv",algo="sha256")))
  p <- entries$path
  replaced <- startsWith(p,"output/part1/") |
    p %in% c("output/hex_features.rds","output/feature_list.csv","output/feature_coverage_audit.csv",
      "output/part2/baseline_fixed_cluster_assignments.csv","output/part2/baseline_fixed_cluster_assignment_summary.csv") |
    grepl("^output/amenity_cluster_",p) | grepl("^figures/03[deg]_",p)
  # The older event-stage inventory pins this annual panel. Verify the new
  # policy before releasing that one derived file; retain its original hash.
  if (file.exists("docs/decisions/0014-eviction-ambiguity-keeps-cells.md")) {
    annual <- read.csv("output/eviction_filings_complete_by_hex_year.csv")
    stopifnot(all(annual$eviction_ambiguity_rule == "flag_unassigned_cases_keep_cells_v1"),
      identical(annual$count_observed, annual$source_covered & annual$period_complete),
      identical(annual$has_unassigned_ambiguous_cases, annual$unresolved_candidate_cases > 0L),
      identical(is.na(annual$eviction_cases), !annual$count_observed))
    replaced <- replaced | p == "output/eviction_filings_complete_by_hex_year.csv"
  }
  # Decision 0015 explicitly rebuilds the unit hierarchy and its diagnostics.
  # These are derived products, not permanently immutable inputs to an older
  # event-stage run. Keep raw sources and canonical grid/court geometry pinned.
  if (file.exists("docs/decisions/0015-residential-property-geography.md")) {
    source("R/eviction_property_geography.R")
    geography <- read_eviction_property_geography()
    stopifnot(!is.null(geography),
      all(geography$property_geography_rule == eviction_property_geography_version()))
    unit_products <- grepl(paste0("^output/(residential_parcels_unit_|residential_unit_|",
      "unit_calibration_|unit_overcount_|williamson_certified_residential_supplement)"),p) |
      p %in% c("output/corporate_owned_parcels_sf.rds",
        "output/corporate_ownership_by_hex_unit_shadow.rds",
        "output/corporate_ownership_by_hex.csv","output/corporate_ownership_by_hex.rds",
        "output/costar_parcel_unit_calibration_matches.csv",
        "output/residential_parcel_universe_by_county.csv","output/residential_parcels_for_hex_sf.rds",
        "output/targeted_unit_adjustment_diagnostics.csv")
    replaced <- replaced | unit_products
  }
  # Decision 0020 explicitly supersedes these derived aggregations. Raw
  # source caches are deliberately absent from this allowlist. Current source
  # manifests and the independent grid-coverage test validate replacements.
  if (file.exists("docs/decisions/0020-full-purpose-h3-grid.md")) {
    source("R/grid_contract.R")
    stopifnot(grid_contract()$version == "austin_full_20260429_dogs_head_20260601_v2")
    grid_products <- c("output/311_requests_by_hex_summary.csv", "output/311_requests_by_hex_summary.rds",
      "output/311_requests_by_hex_year.csv", "output/311_service_request_counts.csv",
      "output/311_service_request_selection.csv", "output/acs_dasymetric_allocation_qa.csv",
      "output/acs_dasymetric_block_hex_allocation.csv", "output/acs_dasymetric_block_hex_allocation.rds",
      "output/acs_dasymetric_hex_bg_crosswalk.csv", "output/acs_dasymetric_hex_bg_crosswalk.rds",
      "output/acs_demographics_by_hex.csv", "output/acs_demographics_by_hex.rds",
      "output/acs_rent_by_hex_vintage.csv", "output/acs_rent_by_hex_vintage.rds",
      "output/acs_rent_dasymetric_crosswalk_qa.csv", "output/acs_rent_dominant_sources_by_hex_vintage.csv",
      "output/acs_rent_trends_by_hex.csv", "output/acs_rent_trends_by_hex.rds",
      "output/amenity_change_features_by_hex.csv", "output/amenity_change_features_by_hex.rds",
      "output/amenity_events_geocoded.rds", "output/amenity_geocoding_method_qa.csv",
      "output/amenity_geocoding_qa.csv", "output/amenity_hex_distribution_qa.csv",
      "output/demolition_permits_annual_qa.csv", "output/demolition_permits_by_hex_year.csv",
      "output/demolition_permits_source_qa.csv", "output/demolition_permits_unmatched_qa.csv",
      "output/hex_grid.rds", "output/part2/acs/acs_features_paired.rds",
      "output/part2/amenities/amenity_features_paired.rds", "output/part2/ownership/ownership_common_support_by_hex_year.rds",
      "output/part3/demolition_coverage_current_snapshot_qa.csv", "output/part3/demolition_coverage_current_snapshot_summary.csv",
      "output/part3/demolition_historical_coverage_by_hex_year.csv",
      "output/part3/demolition_panel_source_manifest.csv")
    # The separately regenerated H3 demonstration consumes that same grid
    # and adopted boundary; it does not alter fitted analysis artifacts.
    grid_products <- c(grid_products, "figures/10_hex_grid_city_boundary.png",
      "figures/10_hex_grid_city_boundary.pdf")
    replaced <- replaced | p %in% grid_products
  }
  # The isolated CoStar overlay is refreshable after production rebuilds. Its
  # current manifest must pin the approved baseline and every consumed input.
  # Release only declared generated leaf products, never dated repair/audit
  # archives, source evidence, or other outputs beneath the same directory.
  costar_manifest_path <- "output/costar_context/manifest.json"
  if (file.exists(costar_manifest_path) && file.exists("config/costar_location_reviews.json")) {
    overlay <- jsonlite::read_json(costar_manifest_path, simplifyVector = TRUE)
    stopifnot(identical(overlay$schema_version,"costar-context-v1"),
      isTRUE(overlay$protected_outputs_unchanged),
      identical(overlay$config$output_dir,"output/costar_context"))
    for (pins in list(overlay$input_sha256,overlay$protected_sha256)) {
      stopifnot(length(pins)>0L)
      for (path in names(pins)) stopifnot(file.exists(path),
        identical(digest::digest(file=path,algo="sha256"),pins[[path]]))
    }
    generated <- c("cell_context.rds","cell_context.csv","property_quarters.rds","property_quarters.csv",
      "property_hex_crosswalk.rds","property_hex_crosswalk.csv","manifest.json","coverage_summary.csv",
      "conflicting_records.csv","quarter_coverage.csv","support_sensitivity.csv","intake_summary.csv",
      "parcel_link_audit.csv","geocode_audit.csv","location_review_audit.csv","unresolved_location_properties.csv",
      "asking_yoy_property_pairs.csv","asking_qoq_property_pairs.csv","effective_yoy_property_pairs.csv",
      "inventory_review_queue.csv","coverage_by_cluster.csv","verification.json","context_map.html")
    replaced <- replaced | p %in% file.path("output/costar_context",generated)
  }
  # Decision 0021 rebuilds these grid-dependent stages. Pin their current
  # products to the before/after receipts from the matching expanded-grid run.
  refreshed <- grepl(paste0("^output/(amenity_source_(audit|candidates)|appraisal_|",
    "eviction_filings_(by_hex|full_geocoded_hex|monthly_by_jp)|land_use_unit_classification_|",
    "nonresidential_unit_|map_orientation_reference|ownership_(change_interval_audit|",
    "snapshot_coverage|transaction_)|transaction_(event_type_qa|history_coverage|source_year_qa)|",
    "williamson_eviction_geocode(_arcgis|_coa|_local)?_(qa|review))"), p) & !replaced
  if (any(refreshed)) {
    root <- "output/part2/matrix"
    run <- jsonlite::read_json(file.path(root, "part2_matrix_run_manifest.json"))
    stopifnot(run$audit_hexes == grid_contract()$grid_cells)
    before <- readRDS(file.path(root, "existing_outputs_before.rds"))
    after <- read.csv(file.path(root, "existing_outputs_preservation_after.csv"))
    stopifnot(identical(before$path, after$path), identical(before$sha256, after$sha256))
    i <- match(p[refreshed], sub(paste0(normalizePath("."), "/"), "", after$path, fixed = TRUE))
    stopifnot(!anyNA(i))
    entries$sha256[refreshed] <- after$sha256[i]
  }
  # Other files remain protected by their dated inventories.
  entries[!replaced,,drop=FALSE]
}
