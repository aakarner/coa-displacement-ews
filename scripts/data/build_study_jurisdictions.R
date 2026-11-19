# Apply the Dog's Head annexation to the adopted April jurisdiction snapshot.
# All other geography and the original snapshot used for historical QA are retained.
library(sf)
base_path <- "data/BOUNDARIES_jurisdictions_20260429.geojson"
stopifnot(identical(digest::digest(file = base_path, algo = "sha256"),
  "f020a2441f63150746a80616e83ae163c47839d43b5b248357aeffc5d9d5b39f"))
base <- st_read(base_path, quiet = TRUE)
dogs <- st_read("config/geography/dogs_head.geojson", quiet = TRUE)
stopifnot(nrow(dogs) == 4L, !anyDuplicated(dogs$GLOBALID),
  all(dogs$ORDINANCE_NUMBER == "20260521-060"),
  all(dogs$JURISDICTION_CASE_NUMBER == "C7a-2026-0003"),
  all(dogs$JURISDICTION_TYPE == "FULL"),
  all(as.Date(as.POSIXct(dogs$EFFECTIVE_DATE / 1000, origin = "1970-01-01", tz = "UTC")) == as.Date("2026-06-01")))
footprint <- st_union(st_make_valid(st_transform(st_geometry(dogs), 3083)))

# Reclassify only overlapping territory. Keep original coordinates wherever possible.
projected <- st_make_valid(st_transform(st_geometry(base), 3083))
overlaps <- which(lengths(st_intersects(projected, footprint)) > 0L &
  !(base$city_name == "CITY OF AUSTIN" & base$jurisdiction_type == "FULL"))
for (i in overlaps) {
  remainder <- st_difference(projected[i], footprint)
  polygons <- suppressWarnings(st_collection_extract(remainder, "POLYGON"))
  if (length(polygons) && !all(st_is_empty(polygons))) {
    st_geometry(base)[i] <- st_transform(st_union(polygons), st_crs(base))
  } else {
    st_geometry(base)[i] <- st_sfc(st_multipolygon(), crs = st_crs(base))
  }
}
base <- base[!st_is_empty(base), ]
added <- st_sf(city_name = "CITY OF AUSTIN", jurisdiction_type = "FULL",
  jurisdiction_label = "AUSTIN FULL", geometry = st_transform(footprint, st_crs(base)))
combined <- dplyr::bind_rows(base, added)
output_path <- "data/study_jurisdictions_dogs_head.geojson"
candidate <- tempfile("study_jurisdictions_", tmpdir = dirname(output_path), fileext = ".geojson")
tryCatch({
  st_write(combined, candidate, layer = "study_jurisdictions_dogs_head",
    layer_options = "COORDINATE_PRECISION=15", quiet = TRUE)
  if (!file.exists(output_path) ||
      digest::digest(file = candidate, algo = "sha256") != digest::digest(file = output_path, algo = "sha256")) {
    stopifnot(file.rename(candidate, output_path))
  }
}, finally = unlink(candidate))
