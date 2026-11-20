# Independently reconcile the full folder universe, opening windows and two index recipes.
audit_complaint_streams <- function(support) {
  x <- as.data.frame(support)
  ledger <- readRDS("output/code_folders/events.rds")
  raw <- data.table::fread("data/CC_Folders_2016_2026_v2.csv", colClasses = "character",
    select = c("FOLDERRSN", "OPENED_DATE", "FOLDERDESCRIPTION", "SERVICEREQUESTNUMBER", "REPORTEDBY", "REPEATOFFENDERRELATED", "PROPX", "PROPY"))
  stopifnot(!anyDuplicated(ledger$folder_id), !anyDuplicated(raw$FOLDERRSN), setequal(raw$FOLDERRSN, ledger$folder_id))
  raw <- raw[match(ledger$folder_id, raw$FOLDERRSN), ]
  date <- as.Date(substr(raw$OPENED_DATE, 1, 10))
  stopifnot(all(as.Date(ledger$opened) == date),
    identical(ledger$request_link == "blank", trimws(raw$SERVICEREQUESTNUMBER) %in% c("", NA)),
    identical(ledger$investigator_reported %in% TRUE, tolower(trimws(raw$REPORTEDBY)) %in% "investigator"),
    identical(ledger$program_related %in% TRUE, trimws(raw$REPEATOFFENDERRELATED) %in% "Yes"))
  groups <- list(structure_condition = startsWith(trimws(raw$FOLDERDESCRIPTION), "Structure Condition"),
                 property_abatement = startsWith(trimws(raw$FOLDERDESCRIPTION), "Property Abatement"))
  mapped <- ledger$inside_city %in% TRUE & !is.na(ledger$hex_id)
  # Reassign unnumbered program cases directly from their source property points.
  # This catches dropping them at the spatial join even if ledger rows survive.
  px <- as.numeric(raw$PROPX)
  py <- as.numeric(raw$PROPY)
  check <- which(date >= as.Date("2025-04-02") & date <= as.Date("2026-04-01") &
    raw$REPEATOFFENDERRELATED == "Yes" & trimws(raw$SERVICEREQUESTNUMBER) %in% c("", NA) &
    (groups$structure_condition %in% TRUE | groups$property_abatement %in% TRUE) &
    is.finite(px) & is.finite(py) & px > 0 & py > 0)
  stopifnot(length(check) > 0L)
  points <- sf::st_as_sf(data.frame(x = px[check], y = py[check]), coords = c("x", "y"), crs = 2277)
  grid <- sf::st_transform(readRDS("output/hex_grid.rds"), 2277)
  matches <- sf::st_intersects(points, grid)
  expected_hex <- vapply(matches, function(i) if (length(i) == 1L) grid$hex_id[i] else NA_integer_, integer(1))
  stopifnot(identical(ledger$hex_id[check], expected_hex), all(ledger$location_source[check] == "folder_xy"))
  periods <- sort(unique(as.character(x$analysis_as_of_date)))
  for (period in periods) {
    rows <- which(as.character(x$analysis_as_of_date) == period)
    recent_start <- as.Date(paste0(as.integer(substr(period, 1, 4)) - 1, substr(period, 5, 10))) + 1
    prior_start <- as.Date(paste0(as.integer(substr(period, 1, 4)) - 2, substr(period, 5, 10))) + 1
    for (stream in names(groups)) {
      group <- groups[[stream]] %in% TRUE
      stopifnot(identical(group, ledger$category == stream))
      for (window in c("recent", "previous")) {
        in_window <- if (window == "recent") date >= recent_start & date <= as.Date(period) else
          date >= prior_start & date < recent_start
        ids <- ledger$hex_id[group & mapped & in_window]
        count <- as.numeric(table(factor(ids, levels = x$hex_id[rows])))
        count[!(x$sr_311_in_current_city_scope[rows] & x$sr_311_geography_source_covered[rows] %in% TRUE)] <- NA_real_
        x[[paste(stream, window, sep = "_")]][rows] <- count
      }
    }
  }
  ref <- x$analysis_as_of_date == as.Date(periods[1])
  for (stream in c("structure_condition", "property_abatement")) {
    latest <- x[[paste0(stream, "_recent")]]
    prior <- x[[paste0(stream, "_previous")]]
    raw <- list(rate = 100 * latest / x$sr_311_rate_units_denominator,
                density = latest / x$area_km2, change = 100 * (latest - prior) / x$sr_311_rate_units_denominator)
    columns <- paste(stream, names(raw), "score", sep = "_")
    for (term in names(raw)) {
      v <- raw[[term]]
      bounds <- if (term == "change") c(-1, 1) * quantile(abs(v[ref]), .99, na.rm = TRUE) else
        quantile(v[ref], c(.01, .99), na.rm = TRUE)
      x[[paste(stream, term, "score", sep = "_")]] <- if (diff(bounds) > 0)
        100 * pmin(1, pmax(0, (v - bounds[1]) / diff(bounds))) else
        ifelse(is.na(v), NA_real_, if (term == "change") 50 else 0)
    }
    x[[stream]] <- rowMeans(x[columns])
  }
  x
}
