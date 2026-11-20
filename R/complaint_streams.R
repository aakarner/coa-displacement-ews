# The City folder export defines each event, date and category. The public 311
# crosswalk is optional location evidence. Existing geographic support and
# signed rate, density and change scoring are shared with the other runs.
complaint_stream_inputs <- function() {
  c("output/code_folders/events.rds", "scripts/features/build_code_folder_events.R",
    "data/CC_Folders_2016_2026_v2.csv", "config/311_code_complaint_categories.csv",
    "data/raw_311/cc_folder_code_requests.csv", "data/study_jurisdictions_dogs_head.geojson",
    "output/hex_grid.rds", "R/complaint_streams.R")
}
score_complaint_streams <- function(features, reference_date) {
  features <- as.data.frame(features)
  ledger <- readRDS("output/code_folders/events.rds")
  stopifnot(!anyDuplicated(ledger$folder_id), min(features$analysis_as_of_date) == reference_date)
  mapped <- ledger[ledger$inside_city %in% TRUE & !is.na(ledger$hex_id), ]
  # A folder's eligibility depends on the study geography, independently of
  # the completeness, ambiguity or presence of public service requests.
  features$code_folder_geography_usable <- features$sr_311_in_current_city_scope &
    features$sr_311_geography_source_covered %in% TRUE
  components <- part2_event_components("sr_311_pressure_index")
  for (stream in c("structure_condition","property_abatement")) {
    for (suffix in c("","_recent","_rate_score","_density_score","_change_score"))
      features[[paste0(stream,suffix)]] <- rep(NA_real_,nrow(features))
  }
  scales <- list()
  for (date_text in sort(unique(as.character(features$analysis_as_of_date)))) {
    rows <- which(as.character(features$analysis_as_of_date) == date_text)
    d <- as.data.frame(features[rows, ])
    recent_start <- unique(d$sr_311_latest_12mo_start)
    previous_start <- unique(d$sr_311_previous_12mo_start)
    stopifnot(length(recent_start) == 1L, length(previous_start) == 1L)
    events <- mapped[mapped$opened >= previous_start & mapped$opened <= as.Date(date_text), ]
    recent_window <- events$opened >= recent_start
    ids <- match(events$hex_id, d$hex_id)
    for (stream in c("structure_condition","property_abatement")) {
      belongs <- events$category %in% stream
      recent <- tabulate(ids[belongs & recent_window],nrow(d))
      previous <- tabulate(ids[belongs & !recent_window],nrow(d))
      recent[!d$code_folder_geography_usable] <- NA_integer_
      previous[!d$code_folder_geography_usable] <- NA_integer_
      d[components] <- list(100*recent/d$sr_311_rate_units_denominator, recent/d$area_km2,
                            100*(recent-previous)/d$sr_311_rate_units_denominator)
      if (as.Date(date_text)==reference_date) scales[[stream]] <- part2_fit_event_scaling(
        d,components,"sr_311_pressure_index",reference_date)
      scored <- part2_apply_event_scaling(d,scales[[stream]])$features
      features[[stream]][rows] <- scored$sr_311_pressure_index
      features[[paste0(stream,"_recent")]][rows] <- recent
      for (i in seq_along(components)) {
        suffix <- c("rate_score","density_score","change_score")[i]
        features[[paste(stream,suffix,sep="_")]][rows] <- scored[[paste0(components[i],"_score")]]
      }
    }
  }
  list(features=features, scaling=scales)
}
