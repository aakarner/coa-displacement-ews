# Compare rebuilt production with the preserved pre-North-Bluff endpoint.
# Run after both cluster models and interpretations are finalized.
suppressPackageStartupMessages({library(dplyr);library(readr);library(sf)})
root <- 'output/north_bluff_rebuild_20261008'; before <- file.path(root,'before')
eq <- function(a,b) stopifnot(isTRUE(all.equal(a,b,check.attributes=FALSE,tolerance=1e-9)))
oldm <- st_drop_geometry(readRDS(file.path(before,'output/part1/measurement/current_measurement.rds')))
newm <- st_drop_geometry(readRDS('output/part1/measurement/current_measurement.rds'))
oldm <- oldm[match(newm$hex_id,oldm$hex_id),]
eq(oldm$hex_id,newm$hex_id)
delta <- newm$residential_units-oldm$residential_units
stopifnot(identical(newm$hex_id[abs(delta)>1e-8],6894L));eq(sum(delta),271)
oldledger <- readRDS(file.path(before,'output/part2/evictions/eviction_case_ledger.rds'))
ledger <- readRDS('output/part2/evictions/eviction_case_ledger.rds')
stopifnot(setequal(oldledger$case_number,ledger$case_number))
oldledger <- oldledger[match(ledger$case_number,oldledger$case_number),]
for(n in c('case_number','file_date','assignment_status','assigned_hex_key','original_assigned_hex_key'))eq(ledger[[n]],oldledger[[n]])
changed <- coalesce(ledger$property_assignment_status,'NA')!=coalesce(oldledger$property_assignment_status,'NA') |
 coalesce(ledger$property_id,'NA')!=coalesce(oldledger$property_id,'NA')
write_csv(ledger[changed,],file.path(root,'changed_property_links.csv'))
recent <- ledger$file_date>=as.Date('2025-04-02') & ledger$file_date<=as.Date('2026-04-01')
stopifnot(sum(changed)==18L,sum(changed & recent,na.rm=TRUE)==5L)
old <- read_csv(file.path(before,'output/part1/baseline_cluster_assignments.csv'),show_col_types=FALSE)
new <- read_csv('output/part1/baseline_cluster_assignments.csv',show_col_types=FALSE)
j <- inner_join(old,new,by='hex_id',suffix=c('_old','_new'))
write_csv(count(j,tentative_name_old,tentative_name_new,name='hexes'),file.path(root,'part1_profile_transitions.csv'))
write_csv(count(new,tentative_name,concern_level,name='hexes'),file.path(root,'part1_profile_sizes.csv'))
write_csv(filter(j,tentative_name_old!=tentative_name_new),file.path(root,'part1_changed_profiles.csv'))
write_csv(anti_join(new,select(old,hex_id),by='hex_id'),file.path(root,'part1_newly_eligible.csv'))
write_csv(anti_join(old,select(new,hex_id),by='hex_id'),file.path(root,'part1_no_longer_eligible.csv'))
a <- readRDS(file.path(before,'output/part2/clusters/part2_cluster_assignments.rds')) %>% filter(common_comparison_ready)
b <- readRDS('output/part2/clusters/part2_cluster_assignments.rds') %>% filter(common_comparison_ready)
map <- read_csv(file.path(root,'part2_proposed_mapping.csv'),show_col_types=FALSE)
y <- inner_join(a,b,by='hex_id',suffix=c('_old','_new'))
y$baseline_changed <- map$new[match(y$cluster_2025_old,map$old)]!=y$cluster_2025_new
y$fixed_changed <- map$new[match(y$cluster_2026_fixed_old,map$old)]!=y$cluster_2026_fixed_new
write_csv(filter(y,baseline_changed|fixed_changed),file.path(root,'part2_changed_profiles.csv'))
write_csv(anti_join(a,select(b,hex_id),by='hex_id'),file.path(root,'part2_no_longer_eligible.csv'))
write_csv(anti_join(b,select(a,hex_id),by='hex_id'),file.path(root,'part2_newly_eligible.csv'))
selected <- c(6786L,6869L,6870L,6893L,6894L,6895L,6896L,6898L,6900L,6902L,6904L,6906L)
cols <- c('hex_id','residential_units','eviction_cases_latest_12mo','eviction_cases_previous_12mo',
 'eviction_latest_12mo_per_100_units','eviction_pressure_index','sr_311_smoke_signal_latest_12mo',
 'sr_311_smoke_signal_previous_12mo','sr_311_pressure_index','demographic_vulnerability_index',
 'pct_renter','poverty_rate','pct_rent_burden_30plus','median_income','pct_corporate_units',
 'demo_recent','rent_pressure_citywide_index','acs_rent_current_real','acs_rent_growth_recent_annualized_pct',
 'acs_rent_acceleration_pp','amenity_change_index','total_housing_units','total_pop','eviction_unresolved_candidate_cases')
x <- st_drop_geometry(readRDS('output/hex_features.rds')) %>% filter(hex_id %in% selected) %>%
 select(any_of(cols)) %>% left_join(select(new,hex_id,display_cluster,tentative_name,concern_level),by='hex_id')
write_csv(x,file.path(root,'case_study_cells.csv'))
elig <- readRDS('output/part2/matrix/part2_eligibility_by_hex.rds')
write_csv(filter(elig,hex_id==6894L),file.path(root,'cell_6894_paired_eligibility.csv'))
result <- list(
 previous_units=sum(oldm$residential_units),units=sum(newm$residential_units),added_units=sum(delta),
 changed_case_cells=0L,changed_case_statuses=0L,changed_property_links=sum(changed),changed_recent_property_links=sum(changed & recent,na.rm=TRUE),
 part1=list(previous_eligible=nrow(old),eligible=nrow(new),common_eligible=nrow(j),
 newly_eligible=nrow(anti_join(new,select(old,hex_id),by='hex_id')),no_longer_eligible=nrow(anti_join(old,select(new,hex_id),by='hex_id')),
 changed_profile=sum(j$tentative_name_old!=j$tentative_name_new),changed_concern=sum(j$concern_level_old!=j$concern_level_new),same_profile_share=mean(j$tentative_name_old==j$tentative_name_new)),
 part2=list(previous_common_sample=nrow(a),common_sample=nrow(b),shared_cells=nrow(y),
 changed_baseline_profiles=sum(y$baseline_changed),changed_current_fixed_profiles=sum(y$fixed_changed),
 previous_temporal_switches=sum(a$moved_fixed),temporal_switches=sum(b$moved_fixed)),
 focal_cells=x %>% filter(hex_id %in% c(6894L,6896L,6906L)))
jsonlite::write_json(result,file.path(root,'rebuild_comparison.json'),pretty=TRUE,auto_unbox=TRUE,digits=NA)
print(result)
