# Stage and verify the North Bluff denominator repair without a cluster refit.
suppressPackageStartupMessages({library(dplyr);library(readr);library(sf)})
source('R/reviewed_unit_properties.R')
root <- 'tmp/north_bluff_20261008'
dir.create(root, recursive=TRUE, showWarnings=FALSE)
paths <- c(units='output/residential_parcels_unit_promoted.rds',
  ledger='output/part2/evictions/eviction_case_ledger.rds',
  measurement='output/part1/measurement/current_measurement.rds',
  clusters='output/part1/baseline_cluster_assignments.csv', site='site/index.html')
before <- vapply(paths,digest::digest,character(1),file=TRUE,algo='sha256')
reviews <- read_reviewed_unit_properties('config/north_bluff_property_reviews.json')
p <- readRDS(paths[['units']]); grid <- readRDS('output/hex_grid.rds')
ids <- unlist(lapply(reviews$projects, `[[`, 'parcel_ids'))
stopifnot(length(ids)==271L, !any(ids %in% p$parcel_id), !'575351' %in% p$parcel_id)
z <- apply_reviewed_unit_properties(p,reviews,grid)
k <- match(p$parcel_id,z$parcels$parcel_id)
# The review helper initializes metadata; retain prior reviews for every old row.
for(f in grep('^unit_review_',names(p),value=TRUE)) z$parcels[[f]][k] <- p[[f]]
i <- z$parcels$parcel_id %in% ids
z$parcels$units_calibrated_targeted[i] <- z$parcels$promoted_units[i]
z$parcels$property_units_targeted[i] <- z$parcels$promoted_units[i]
z$parcels$unit_land_use_validation_excluded[i] <- FALSE
stopifnot(nrow(z$parcels)==nrow(p)+271L, !anyDuplicated(z$parcels$parcel_id),
  sum(z$audit$delta)==271L, all(z$parcels$promoted_units[i]==1))
for(f in names(p)) stopifnot(identical(p[[f]],z$parcels[[f]][k]))
validate_reviewed_unit_surface(z$parcels,read_reviewed_unit_properties())
saveRDS(z$parcels,file.path(root,'staged_promoted.rds'))
write_csv(z$audit,file.path(root,'unit_review_audit.csv'))
owner <- read_reviewed_owner_files(reviews$ownership_snapshot_path)
stopifnot(nrow(owner)==542L, !anyDuplicated(owner[c('parcel_id','tax_year')]),
  all(owner$classification_status[owner$tax_year=='2025']=='matched_classified'),
  sum(owner$tax_year=='2024' & owner$classification_status=='source_parcel_not_found')==45L)
write_csv(count(owner,tax_year,classification_status),file.path(root,'ownership_coverage.csv'))
jsonlite::write_json(list(production_applied=FALSE,cluster_refit=FALSE,source_hashes=as.list(before)),
  file.path(root,'baseline.json'),pretty=TRUE,auto_unbox=TRUE)
stopifnot(identical(before,vapply(paths,digest::digest,character(1),file=TRUE,algo='sha256')))
cat('Staged 271 unique homes. All existing parcel fields unchanged. Production products unchanged.\n')
