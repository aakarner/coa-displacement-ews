# Independent North Bluff source identity, denominator and alias safeguards.
suppressPackageStartupMessages({library(testthat);library(dplyr);library(sf)})
source('R/reviewed_unit_properties.R');source('R/eviction_property_reviews.R')
b <- 'data/reviewed_unit_properties/north_bluff_20261008'
r <- read_reviewed_unit_properties('config/north_bluff_property_reviews.json')
h <- jsonlite::read_json(file.path(b,'park_home_source_records.json'))
city <- jsonlite::read_json(file.path(b,'city_subaddresses.json'))$features
unit <- Filter(function(f) identical(f$attributes$PLACE_TYPE,'UNIT') && is.null(f$attributes$DISCONTINUE_DATE),city)
parent <- jsonlite::read_json(file.path(b,'park_parent_source_record.json'))
test_that('unit counts are supported by individual accounts rather than park capacity',{
 expect_length(h,271);expect_length(unit,274);expect_equal(sum(vapply(r$projects,`[[`,numeric(1),'units')),271)
 ids <- vapply(h,function(x)as.character(x$pID),character(1))
 expect_setequal(ids,unlist(lapply(r$projects,`[[`,'parcel_ids')))
 expect_true(all(vapply(h,function(x)x$inactive==0L && x$pYear==2025L && x$propType=='MH',logical(1))))
 expect_equal(parent$pID,575351);expect_equal(parent$propertyIdentification[[1]]$geoID,'0423060239')
 owners <- read_reviewed_owner_files(r$ownership_snapshot_path)
 expect_equal(sum(owners$tax_year=='2024' & owners$classification_status=='source_parcel_not_found'),45)
 expect_true(all(owners$classification_status[owners$tax_year=='2025']=='matched_classified'))
})
config <- jsonlite::read_json('config/eviction_property_address_reviews.json')
config$reviews <- Filter(function(x)x$review_id=='north_bluff_address_20261008',config$reviews)
path <- tempfile(fileext='.json');jsonlite::write_json(config,path,auto_unbox=TRUE,digits=NA)
a <- config$reviews[[1]]
refs <- data.frame(project_id=a$project_id,parcel_id=a$parcel_id,source_county='Travis',operational_units=1,
 unit_hex_id=6894L,lon=a$reference_longitude,lat=a$reference_latitude)
# Derive the park address from local evidence and use synthetic unit suffixes.
home <- r$projects[[1]]$supplement
street <- sub(' UNIT .*$', '', home$situs_address)
full <- sub(' DR$', ' DRIVE', street)
city_zip <- paste0(', AUSTIN, TX ', home$situs_zip)
addr <- paste0(c(paste0(full, ', LOT #ZZ01'), paste0(street, ' #ZZ02'),
 paste0(street, ', UNIT ZZ03-A'), full, sub(' ', ' 1/2 ', street),
 sub('^[0-9]+', '999999', street), street, paste0(street, ', LOT ZZ04')), city_zip)
addr[7] <- sub('[0-9]{5}$', '00000', addr[7])
addr[8] <- sub('AUSTIN', 'DALLAS', addr[8])
g <- data.frame(source_county='Travis',address_for_geocoding=addr,
 longitude=a$reference_longitude, latitude=a$reference_latitude,
 property_id=NA_character_,property_hex_id=NA_integer_,property_link_status='unverified',reference_distance_m=NA_real_)
test_that('alias covers observed lot syntax but excludes utility and other addresses',{
 z <- apply_reviewed_property_addresses(g,refs,path)$rows
 expect_equal(which(z$property_link_status=='verified'),1:4)
 wrong_county <- g;wrong_county$source_county <- 'Williamson'
 expect_true(all(is.na(apply_reviewed_property_addresses(wrong_county,refs,path)$rows$property_id)))
 bad <- refs;bad$unit_hex_id <- 6904L
 expect_error(apply_reviewed_property_addresses(g,bad,path))
})
test_that('shared park reference is inside the footprint, City and cell 6894',{
 p <- st_read(file.path(b,'footprints.geojson'),quiet=TRUE)
 pt <- st_as_sf(refs,coords=c('lon','lat'),crs=4326)
 grid <- readRDS('output/hex_grid.rds')
 expect_true(lengths(st_within(pt,p))==1L)
 expect_equal(grid$hex_id[st_within(st_transform(pt,st_crs(grid)),grid)[[1]]],6894L)
 city <- st_read('data/BOUNDARIES_jurisdictions_20260429.geojson',quiet=TRUE) %>%
  filter(toupper(trimws(city_name))=='CITY OF AUSTIN',toupper(trimws(jurisdiction_type))=='FULL') %>%
  st_transform(3083) %>% st_make_valid() %>% summarise()
 pp <- st_transform(p,3083)
 expect_gt(as.numeric(sum(st_area(suppressWarnings(st_intersection(pp,city))))/sum(st_area(pp))),.999)
})
unlink(path)
