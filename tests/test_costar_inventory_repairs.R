suppressPackageStartupMessages({library(dplyr);library(sf)})
source("R/reviewed_unit_properties.R")
reviews <- read_reviewed_unit_properties("config/costar_inventory_property_reviews.json")
before <- readRDS("output/costar_context/repair_20261023/before/output/residential_parcels_unit_promoted.rds")
grid <- readRDS("output/hex_grid.rds")
z <- apply_reviewed_unit_properties(before, reviews, grid)
ids <- unlist(lapply(reviews$projects, `[[`, "parcel_ids"))
stopifnot(sum(z$audit$delta)==681, nrow(z$parcels)==nrow(before),
  identical(before$lon,z$parcels$lon), identical(before$lat,z$parcels$lat),
  identical(before$owner_names,z$parcels$owner_names),
  identical(before$promoted_units[!before$parcel_id %in% ids], z$parcels$promoted_units[!before$parcel_id %in% ids]))
for(r in reviews$projects) stopifnot(sum(z$parcels$promoted_units[z$parcels$parcel_id %in% unlist(r$parcel_ids)])==r$units)
reject <- function(expr, pattern) {
  e <- tryCatch({force(expr);NULL},error=identity)
  stopifnot(inherits(e,"error"),grepl(pattern,conditionMessage(e),fixed=TRUE))
}
bad <- reviews; bad$projects[[2]]$allocation_weights <- NULL
reject(apply_reviewed_unit_properties(before,bad,grid),"valid existing allocation")
bad <- before; bad$promoted_units[bad$parcel_id=="195950"] <- 1
reject(apply_reviewed_unit_properties(bad,reviews,grid),"previous inventory changed")
bad <- reviews; bad$projects[[2]]$allocation_weights <- list("195950"=2)
reject(apply_reviewed_unit_properties(before,bad,grid),"valid existing allocation")
cat("Three reviewed totals add exactly 681 units; existing geometry/owners retained; zero-count and drift guards pass.\n")
