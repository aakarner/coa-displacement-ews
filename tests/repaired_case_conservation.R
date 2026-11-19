# Decision 0020 can admit an old outside-grid location or refine its exclusion
# reason. The precision rule can remove coarse candidates. Neither change
# licenses loss/reassignment of a previously precise in-grid case.
assert_repaired_raw_case_conservation <- function(x, old, old_raw_column) {
  stopifnot(identical(x$case_number, old$case_number))
  precise <- !x$has_rejected_imprecise_geocode
  outside <- old$assignment_status %in% c('excluded_reliable_geocode_outside_grid',
    'excluded_mixed_inside_outside_grid')
  grid_change <- precise & outside & x$assignment_status != old$assignment_status
  if(any(grid_change)) {
    stopifnot(file.exists('docs/decisions/0020-full-purpose-h3-grid.md'))
    accepted <- grid_change & x$assignment_status == 'assigned_unique_hex'
    stopifnot(all(as.integer(x$original_assigned_hex_key[accepted]) > 7027L),
      all(x$assignment_status[grid_change & !accepted] %in%
        c('excluded_reliable_geocode_outside_study_geography',
          'excluded_mixed_inside_outside_study_geography')),
      all(is.na(x$original_assigned_hex_key[grid_change & !accepted])))
  }
  # Decision 0021 can admit a precise address in the annexation even if the
  # center of its hex was already in Austin. Verify the source points themselves.
  annexation <- precise & old$assignment_status == "excluded_reliable_geocode_outside_study_geography" &
    x$assignment_status == "assigned_unique_hex"
  if (any(annexation)) {
    admitted <- x[annexation, c("case_number", "source_county", "original_assigned_hex_key")]
    stopifnot(all(admitted$source_county == "Travis"))
    filings <- readr::read_csv("output/eviction_filings_prepared_for_geocoding.csv",
      col_select = c(case_number, jp_district, address_for_geocoding, geocoding_candidate),
      show_col_types = FALSE)
    filings$case_number <- toupper(paste("Travis", filings$jp_district, trimws(filings$case_number), sep = ":"))
    filings <- filings[filings$case_number %in% admitted$case_number & filings$geocoding_candidate, ]
    geocodes <- readr::read_csv("output/eviction_addresses_geocoded.csv",
      col_select = c(address_for_geocoding, longitude, latitude, addr_type, status, score), show_col_types = FALSE)
    locations <- dplyr::inner_join(filings, geocodes, by = "address_for_geocoding", relationship = "many-to-one")
    source("R/eviction_panel.R", local = TRUE)
    stopifnot(setequal(locations$case_number, admitted$case_number),
      all(assess_eviction_geocodes(locations)$geocode_location_usable))
    points <- sf::st_transform(sf::st_as_sf(locations, coords = c("longitude", "latitude"), crs = 4326), 3083)
    dogs <- sf::st_transform(sf::st_read("config/geography/dogs_head.geojson", quiet = TRUE), 3083)
    april <- sf::st_read("data/BOUNDARIES_jurisdictions_20260429.geojson", quiet = TRUE)
    april <- april[april$city_name == "CITY OF AUSTIN" & april$jurisdiction_type == "FULL", ]
    grid <- sf::st_transform(readRDS("output/hex_grid.rds"), 3083)
    hits <- sf::st_within(points, grid)
    stopifnot(all(lengths(sf::st_covered_by(points, dogs)) > 0L),
      all(lengths(sf::st_covered_by(points, sf::st_make_valid(sf::st_transform(april, 3083)))) == 0L),
      all(lengths(hits) == 1L),
      all(grid$hex_id[unlist(hits)] == admitted$original_assigned_hex_key[match(points$case_number, admitted$case_number)]))
  }
  grid_change <- grid_change | annexation
  stable <- precise & !grid_change
  stopifnot(identical(x$assignment_status[stable], old$assignment_status[stable]),
    identical(x$original_assigned_hex_key[stable], old[[old_raw_column]][stable]))
  invisible(grid_change)
}
