# One observation per City CODE folder. Request IDs provide optional location evidence.
suppressPackageStartupMessages({library(data.table); library(sf)})
fields <- c("FOLDERRSN", "CASE_ID", "OPENED_DATE", "FOLDERDESCRIPTION", "REPORTEDBY",
            "REPEATOFFENDERRELATED", "SERVICEREQUESTNUMBER", "PROPX", "PROPY", "ADDRESS_LONG")
folders <- fread("data/CC_Folders_2016_2026_v2.csv", select = fields, colClasses = "character")
setnames(folders, fields, c("folder_id", "case_id", "opened", "description", "reporter",
         "program", "sr_number", "x", "y", "address"))
folders[, opened := as.IDate(substr(opened, 1, 10))]
stopifnot(!anyNA(folders$opened), !anyNA(folders$folder_id), !anyDuplicated(folders$folder_id),
          !anyDuplicated(folders$case_id), all(nzchar(folders$folder_id)))
folders[, sr_number := trimws(sr_number)]
folders[, category := fcase(trimws(description) == "SWS Chp 15 Violation(s)", "sws_chapter_15",
                           trimws(description) %in% c("", "Unknown", NA), "unknown", default = NA_character_)]
codes <- fread("config/311_code_complaint_categories.csv")
for (i in seq_len(nrow(codes))) {
  folders[grepl(codes$description_pattern[i], trimws(description)), category := codes$complaint_category[i]]
}
stopifnot(!anyNA(folders$category), all(trimws(folders$program) %in% c("", "Yes", "No", NA)))
folders[, investigator_reported := fifelse(trimws(reporter) %in% c("", NA), NA, tolower(trimws(reporter)) == "investigator")]
folders[, program_related := fifelse(trimws(program) %in% c("", NA), NA, trimws(program) == "Yes")]
folders[, address := toupper(trimws(gsub("[[:space:]]+", " ", address)))]
folders[, x := as.numeric(x)]
folders[, y := as.numeric(y)]
folders[, location_source := "unlocated"]
folders[between(x, 2e6, 4e6) & between(y, 9e6, 11e6), location_source := "folder_xy"]
# Transform each distinct location only once. Repeated folder IDs never arise from the join.
xy <- unique(folders[location_source == "folder_xy", .(x, y)])
ll <- st_coordinates(st_transform(st_as_sf(xy, coords = c("x", "y"), crs = 2277), 4326))
xy[, c("longitude", "latitude") := list(ll[, 1], ll[, 2])]
folders[xy, on = .(x, y), c("longitude", "latitude") := list(i.longitude, i.latitude)]
calls <- fread("data/raw_311/cc_folder_code_requests.csv", select = c("sr_number","sr_location_lat","sr_location_long"))
stopifnot(!anyDuplicated(calls$sr_number))
folders[, request_link := fcase(sr_number %in% c("", NA), "blank", sr_number %in% calls$sr_number,
                                "matched_code_request", default = "other_number")]
valid <- calls[between(sr_location_lat, 29.8, 30.7) & between(sr_location_long, -98.3, -97.2)]
idx <- which(folders$location_source == "unlocated" & folders$sr_number %in% valid$sr_number)
linked <- valid[match(folders$sr_number[idx], sr_number)]
folders[idx, c("longitude","latitude","location_source") := list(linked$sr_location_long, linked$sr_location_lat, "linked_request")]
# Exact full address (unit retained) with a single documented City folder point
# by its opening day. Later conflicting evidence cannot affect earlier assignments.
observed <- folders[location_source == "folder_xy" & !address %in% c("", NA),
                    .(first_seen = min(opened)), by = .(address, x, y, longitude, latitude)]
setorder(observed, address, first_seen)
first <- observed[, .(first_day = first_seen[1L], conflict_day = first_seen[2L],
                      longitude = longitude[1L], latitude = latitude[1L]), by = address]
missing <- folders[location_source == "unlocated" & !address %in% c("", NA), .(folder_id, address, opened)]
resolved <- first[missing, on = "address", nomatch = 0L][opened >= first_day & (is.na(conflict_day) | opened < conflict_day)]
folders[resolved, on = "folder_id", c("longitude","latitude","location_source") :=
          list(i.longitude, i.latitude, "prior_exact_folder_address")]
grid <- st_transform(readRDS("output/hex_grid.rds"), 3083)
city <- st_read("data/study_jurisdictions_dogs_head.geojson", quiet = TRUE)
city <- city[toupper(trimws(city$city_name)) == "CITY OF AUSTIN" & toupper(trimws(city$jurisdiction_type)) == "FULL", ]
city <- st_union(st_transform(st_make_valid(city), 3083))
loc <- unique(folders[location_source != "unlocated", .(longitude, latitude)])
points <- st_transform(st_as_sf(loc, coords = c("longitude", "latitude"), crs = 4326), 3083)
hits <- st_intersects(points, grid)
loc[, hex_id := vapply(hits, function(i) if (length(i) == 1L) grid$hex_id[i] else NA_integer_, integer(1))]
loc[, inside_city := lengths(st_covered_by(points, city)) == 1L]
folders[loc, on = .(longitude, latitude), c("hex_id", "inside_city") := list(i.hex_id, i.inside_city)]
ledger <- folders[, .(folder_id, case_id, opened, category, sr_number, request_link, investigator_reported,
                      program_related, location_source, hex_id, inside_city)]
stopifnot(nrow(ledger) == nrow(folders), !anyDuplicated(ledger$folder_id))
dir.create("output/code_folders", recursive = TRUE, showWarnings = FALSE)
saveRDS(as.data.frame(ledger), "output/code_folders/events.rds")
cat(nrow(ledger), "distinct CODE folders.\n")
