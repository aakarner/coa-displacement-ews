# Stage the North Bluff property links and rate; assert every case cell/status is unchanged.
suppressPackageStartupMessages({library(dplyr);library(readr);library(sf)})
source('R/eviction_panel.R');source('R/eviction_coverage.R');source('R/part2_evictions.R');source('R/eviction_property_geography.R');source('R/reviewed_unit_properties.R')
root<-'tmp/north_bluff_20261008';dir.create(root,recursive=TRUE,showWarnings=FALSE)
paths<-c(measurement='output/part1/measurement/current_measurement.rds',ledger='output/part2/evictions/eviction_case_ledger.rds',geography='output/property_geography/eviction_address_properties.rds',units='output/residential_parcels_unit_promoted.rds')
before<-vapply(paths,digest::digest,character(1),file=TRUE,algo='sha256')
refs<-read_csv(file.path(root,'geography/residential_unit_references.csv'),col_types=cols(parcel_id='c'),show_col_types=FALSE)
geography<-readRDS(file.path(root,'geography/eviction_address_properties.rds'))
home_path<-file.path(root,'staged_promoted.rds')
homes<-refs
files<-c(Travis='output/eviction_filings_prepared_for_geocoding.csv',Williamson='output/williamson_eviction_filings_prepared_for_geocoding.csv')
registries<-c(Travis='travis_reviewed',Williamson='williamson_geocode_cascade')
geofiles<-c(Travis='output/eviction_addresses_geocoded.csv',Williamson='output/williamson_eviction_addresses_geocoded_with_arcgis.csv')
f<-lapply(names(files),function(n)part2_eviction_read_filings(files[n],n,registries[n]))
g<-bind_rows(lapply(seq_along(f),function(i)part2_eviction_read_geocodes(geofiles[i],registries[i],f[[i]])))
f<-bind_rows(f)
grid<-readRDS('output/hex_grid.rds')
counties<-read_csv('config/hex_county_assignment_2024.csv',show_col_types=FALSE)
jps<-read_csv('config/williamson_jp_hex_assignment.csv',show_col_types=FALSE)
sc<-read_csv('config/eviction_sources.csv',show_col_types=FALSE)
city<-st_read('data/BOUNDARIES_jurisdictions_20260429.geojson',quiet=TRUE) %>% filter(toupper(trimws(city_name))=='CITY OF AUSTIN',toupper(trimws(jurisdiction_type))=='FULL') %>% st_make_valid() %>% st_transform(3083) %>% summarise()
coverage<-build_eviction_hex_year_coverage(select(counties,hex_id,source_county),2022:2026,sc,jps,as.Date('2026-04-01'))
z<-part2_eviction_resolve(f,g,grid,select(counties,hex_id,source_county),city,part2_eviction_city_reference(grid,city),coverage,property_geography=geography)
saveRDS(z$cases,file.path(root,'staged_case_ledger.rds'))
old<-readRDS(paths[['ledger']]);old<-old[match(z$cases$case_number,old$case_number),]
stopifnot(identical(old$case_number,z$cases$case_number))
comparison<-z$cases %>% mutate(previous_status=old$assignment_status,previous_hex=old$assigned_hex_key,
 changed_status=assignment_status!=previous_status,
 changed_hex=coalesce(assigned_hex_key,'NA')!=coalesce(previous_hex,'NA'))
write_csv(filter(comparison,changed_status|changed_hex),file.path(root,'changed_cases.csv'))
recent<-comparison %>% filter(file_date>=as.Date('2025-04-02'),file_date<=as.Date('2026-04-01'))
stopifnot(identical(old$assignment_status,z$cases$assignment_status),
 identical(old$assigned_hex_key,z$cases$assigned_hex_key))
changed <- comparison %>% mutate(previous_property=old$property_id,
 previous_property_status=old$property_assignment_status) %>%
 filter(coalesce(property_id,'NA')!=coalesce(previous_property,'NA') |
 property_assignment_status!=previous_property_status)
stopifnot(all(changed$property_id=='park_phase:575351'),all(changed$assigned_hex_key=='6894'))
write_csv(changed,file.path(root,'changed_property_links.csv'))
units <- sum(refs$operational_units[refs$unit_hex_id %in% 6894L])
m <- st_drop_geometry(readRDS(paths[['measurement']]))
baseline_units <- m$residential_units[m$hex_id==6894L]
cell <- filter(recent,assigned_hex_key=='6894',assignment_status=='assigned_unique_hex')
stopifnot(nrow(cell)==5L,units==304,baseline_units==33,
 all(cell$property_id=='park_phase:575351'),all(cell$property_assignment_status=='verified_same_hex'))
# New ownership must remain independent of the park owner and source-year-specific.
owner <- read_reviewed_owner_files('data/reviewed_unit_properties/north_bluff_20261008/ownership/home_owner_snapshots.csv')
unknown <- sum(owner$tax_year=='2024' & owner$classification_status=='source_parcel_not_found')
summary <- list(production_applied=FALSE,cluster_refit=FALSE,hex_id=6894L,
 previous_units=baseline_units,staged_units=units,added_homes=271L,recent_filings=nrow(cell),
 previous_filings_per_100_units=100*nrow(cell)/baseline_units,
 staged_filings_per_100_units=100*nrow(cell)/units,
 changed_property_links=nrow(changed),changed_recent_property_links=sum(changed$file_date>=as.Date('2025-04-02')),
 changed_case_statuses=0L,changed_case_cells=0L,missing_2024_home_ownership=unknown,
 estimated_joint_owner_coverage=(units-unknown)/units,
 source_hashes=as.list(before))
jsonlite::write_json(summary,file.path(root,'summary.json'),auto_unbox=TRUE,pretty=TRUE,digits=NA)
stopifnot(identical(before,vapply(paths,digest::digest,character(1),file=TRUE,algo='sha256')))
print(summary[1:14])
