# Independently verify complete boundary coverage and permanent reviewed IDs.
suppressPackageStartupMessages({library(sf);library(dplyr);library(readr)})
source('R/grid_contract.R');m<-grid_contract()
g<-readRDS('output/hex_grid.rds')
b<-readRDS('output/residential_cluster_rebuild_20261007/before/output/hex_grid.rds')
r<-read_csv('config/hex_id_registry.csv',col_types=cols(hex_id='i',h3_index='c'),show_col_types=FALSE)
j<-match(b$hex_id,g$hex_id)
stopifnot(nrow(g)==8031L,nrow(b)==7027L,nrow(r)==nrow(g),!anyDuplicated(g$hex_id),!anyDuplicated(g$h3_index),
 identical(g$hex_id,r$hex_id),identical(g$h3_index,r$h3_index),identical(b$h3_index,g$h3_index[j]),
 identical(st_as_binary(st_geometry(b)),st_as_binary(st_geometry(g[j,]))),
 identical(b$longitude,g$longitude[j]),identical(b$latitude,g$latitude[j]))
c<-st_read(m$boundary_path,quiet=TRUE) %>% filter(toupper(trimws(city_name))=='CITY OF AUSTIN',toupper(trimws(jurisdiction_type))=='FULL') %>% st_transform(3083) %>% st_make_valid() %>% summarise()
gp<-st_transform(g,3083)
missing<-suppressWarnings(st_difference(st_geometry(c),st_union(gp)))
stopifnot(sum(as.numeric(st_area(missing)))<1,
 sum(lengths(st_covered_by(suppressWarnings(st_point_on_surface(gp)),c))>0)==6283L,
 m$city_center_cells==6283L,m$grid_cells==8031L)
old_counties<-read_csv('output/residential_cluster_rebuild_20261007/before/config/hex_county_assignment_2024.csv',show_col_types=FALSE)
counties<-read_csv('config/hex_county_assignment_2024.csv',show_col_types=FALSE)
stopifnot(nrow(counties)==nrow(g),!anyNA(counties$source_county),identical(old_counties$source_county,counties$source_county[match(old_counties$hex_id,counties$hex_id)]))
# This geometry and reference-coordinate fingerprint covers the October grid,
# including the 923 cells added after the original archived endpoint.
prior <- g[g$hex_id <= 7950L, ]
stopifnot(nrow(prior) == 7950L,
  digest::digest(st_as_binary(st_geometry(prior), endian = "little"), algo = "sha256") ==
    "eb87182e25df8cf0c878cb5e89cd29c5405566d817524a716853d0b820c541b1",
  digest::digest(st_drop_geometry(prior)[, c("hex_id","h3_index","longitude","latitude")], algo = "sha256") ==
    "f56fe88db3e6963dec97c4e73f226a3f2490f03931db41ecc4dbecee7f370343")
actions <- st_read("data/Austin_Annexation_History_20260904.geojson", quiet = TRUE) %>%
  filter(JURISDICTION_CASE_NUMBER == "C7a-2026-0003", ORDINANCE_NUMBER == "20260521-060")
dogs <- actions %>% st_transform(3083) %>% st_make_valid() %>% summarise()
april <- st_read("data/BOUNDARIES_jurisdictions_20260429.geojson", quiet = TRUE) %>%
  filter(city_name == "CITY OF AUSTIN", jurisdiction_type == "FULL") %>%
  st_transform(3083) %>% st_make_valid() %>% summarise()
expected <- st_union(st_geometry(april), st_geometry(dogs))
centers <- suppressWarnings(st_point_on_surface(gp))
inside <- function(area) lengths(st_covered_by(centers, area)) > 0L
stopifnot(nrow(actions) == 4L, sum(inside(dogs)) == 88L,
  sum(inside(c) & !inside(april)) == 87L,
  identical(inside(c), inside(april) | inside(dogs)),
  sum(as.numeric(st_area(st_sym_difference(expected, st_geometry(c))))) < 1,
  all(counties$source_county[counties$hex_id > 7950L] == "Travis"))
cat("Verified the Dog’s Head annexation, full City coverage, and all 7,950 prior cells.\n")

old_jp<-read_csv('output/residential_cluster_rebuild_20261007/before/config/williamson_jp_hex_assignment.csv',show_col_types=FALSE)
new_jp<-read_csv('config/williamson_jp_hex_assignment.csv',show_col_types=FALSE)
key<-function(x)paste(x$hex_id,x$effective_start_date)
j<-match(key(old_jp),key(new_jp))
stopifnot(!anyNA(j),identical(old_jp$jp_district,new_jp$jp_district[j]),identical(old_jp$h3_index,new_jp$h3_index[j]))
