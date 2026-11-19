# Verify that every analytical product uses the same expanded geography, even
# when a cell lacks the residential support or history required for a score.
suppressPackageStartupMessages({library(sf); library(readr)})
grid <- readRDS("output/hex_grid.rds")
centers <- suppressWarnings(st_point_on_surface(st_transform(grid, 3083)))
city <- st_read("data/study_jurisdictions_dogs_head.geojson", quiet = TRUE)
city <- city[city$city_name == "CITY OF AUSTIN" & city$jurisdiction_type == "FULL", ]
inside <- lengths(st_covered_by(centers, st_make_valid(st_transform(city, 3083)))) > 0L
scope <- setNames(inside, grid$hex_id)

check_scope <- function(path, field) {
  rows <- read_csv(path, col_select = all_of(c("hex_id", field)), show_col_types = FALSE)
  stopifnot(setequal(rows$hex_id, grid$hex_id),
    identical(rows[[field]], unname(scope[as.character(rows$hex_id)])))
}
check_scope("output/part1/measurement/current_eligibility.csv", "in_current_city_scope")
check_scope("output/part2/matrix/part2_eligibility_by_hex.csv", "in_current_city_scope")
check_scope("output/part2/311/311_features_paired.csv", "sr_311_in_current_city_scope")
check_scope("output/part2/evictions/eviction_features_paired.csv", "eviction_inside_current_city")
check_scope("output/part2/demolitions/demolition_features_paired.csv", "hex_center_inside_current_austin_full")
check_scope("output/eviction_filings_complete_by_hex_year.csv", "hex_center_inside_current_austin_full")
check_scope("output/demolition_permits_by_hex_year.csv", "hex_center_inside_current_austin_full")
april <- st_read("data/BOUNDARIES_jurisdictions_20260429.geojson", quiet = TRUE)
april <- april[april$city_name == "CITY OF AUSTIN" & april$jurisdiction_type == "FULL", ]
new_ids <- grid$hex_id[inside & lengths(st_covered_by(centers, st_make_valid(st_transform(april, 3083)))) == 0L]
history <- read_csv("output/part3/demolition_historical_coverage_by_hex_year.csv", show_col_types = FALSE,
  col_select = c(hex_id, outcome_year, coverage_jurisdiction_type, source_covered))
historical <- history[history$hex_id %in% new_ids & history$outcome_year %in% 2023:2026, ]
stopifnot(length(new_ids) == 87L, nrow(historical) == 87L * 4L,
  all(historical$coverage_jurisdiction_type == "ETJ"), all(!historical$source_covered))

requests <- read_csv("output/part2/311/311_features_paired.csv", show_col_types = FALSE,
  col_select = c(hex_id, sr_311_poc_coverage_usable))
filings <- read_csv("output/part2/evictions/eviction_features_paired.csv", show_col_types = FALSE,
  col_select = c(hex_id, eviction_count_observed))
stopifnot(all(!requests$sr_311_poc_coverage_usable[requests$hex_id %in% new_ids]),
  all(filings$eviction_count_observed[filings$hex_id %in% new_ids]))

labels <- readRDS("output/part3/eviction_demolition_forecast_labels_long.rds")
stopifnot(setequal(labels$hex_id, grid$hex_id))
cat("Verified matching City-center membership in Parts 1, 2 and 3.\n")
