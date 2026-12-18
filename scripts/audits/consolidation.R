# Compare a frozen public checkout, local checkpoint and integrated build.
# Run after both target pipelines. Only aggregates and hex-level results are written.
suppressPackageStartupMessages({library(dplyr); library(readr); library(sf); library(xml2)})
base <- "tmp/consolidation"
out <- "output/consolidation"
dir.create(out, showWarnings = FALSE, recursive = TRUE)
roots <- c(Published=file.path(base,"public"), Local=file.path(base,"local"), Consolidated=".")
save_table <- function(x,name) write_csv(x,file.path(out,paste0(name,".csv")),na="")
labels <- c("Lower pressure","Higher rents","Amenities","Ownership","Abatement",
            "Structure condition","Demolition","Eviction filings")
levels <- c("Low","Moderate","High","Very high")
indicators <- c("rent_pressure_citywide_index","demographic_vulnerability_index",
  "amenity_change_index","ownership_pressure_index","property_abatement",
  "structure_condition","demolition_pressure_index","eviction_pressure_index")
# Use the actual archived map to recover public assignments, including its legend.
# The published commit ships its transition table but no assignment CSV.
map_assignments <- function(root) {
  html <- read_html(file.path(root,"site/index.html"), options=c("RECOVER","HUGE","NONET"))
  calls <- jsonlite::fromJSON(xml_text(xml_find_first(html,
    "//script[@type='application/json' and @data-for]")),simplifyVector=FALSE)$x$calls
  bind_rows(lapply(calls,function(call) {
    if (call$method != "addPolygons" || !is.character(call$args[[3]]) ||
        !startsWith(call$args[[3]],"Cluster ")) return(NULL)
    popup <- unlist(call$args[[5]], use.names=FALSE)
    tibble(hex_id=as.integer(sub(".*Hex ID:</strong> ([0-9]+).*","\\1",popup)),
      group=as.integer(sub("^Cluster ([0-9]+):.*","\\1",call$args[[3]])),
      tier=sub(".*Concern level:</strong> ([^<]+).*","\\1",popup),
      popup=popup)
  }))
}
get_version <- function(version) {
  root <- roots[[version]]
  output <- function(...) file.path(root,"output",...)
  x <- as.data.frame(readRDS(output("part1/measurement/current_measurement.rds")))
  grid <- readRDS(output("hex_grid.rds"))
  a <- map_assignments(root)
  stopifnot(nrow(x)==nrow(grid), !anyDuplicated(a$hex_id), !anyNA(a$hex_id),
    setequal(x$hex_id[x$primary_cluster_eligible],a$hex_id),all(a$tier %in% levels),
    setequal(a$group,1:8), all(x$analysis_as_of_date == as.Date("2026-04-01")))
  x <- x[match(a$hex_id,x$hex_id),]
  if (version=="Published") {
    # Verify the eight reconstructed values against the published, rounded popup values.
    texts <- c("Rent pressure","Demographic vulnerability","Amenity pressure",
      "Corporate ownership pressure","Property-abatement score (0–100)",
      "Structure-condition score (0–100)","Demolition pressure","Eviction pressure")
    for(i in seq_along(indicators)) {
      vals <- round(x[[indicators[i]]],1)
      hits <- mapply(function(p,v) grepl(paste0(texts[i],": ",v,"<"),p,fixed=TRUE) ||
        grepl(paste0(texts[i],": ",v," ("),p,fixed=TRUE),a$popup,vals)
      if (!all(hits)) stop("Published measurement differs for ",texts[i]," in ",sum(!hits)," hexes")
    }
  } else {
    z <- read_csv(output("part1/baseline_cluster_assignments.csv"),show_col_types=FALSE)
    stopifnot(setequal(z$hex_id,a$hex_id), all(z$display_cluster[match(a$hex_id,z$hex_id)]==a$group),
      all(z$concern_level[match(a$hex_id,z$hex_id)]==a$tier))
  }
  x$profile <- labels[a$group]
  x$tier <- a$tier
  x$version <- version
  pair <- read_csv(output("part2/interpretation/part2_concern_assignments.csv"),show_col_types=FALSE) %>%
    filter(common_comparison_ready)
  stopifnot(!anyDuplicated(pair$hex_id),all(pair$moved_fixed==(pair$cluster_2025!=pair$cluster_2026_fixed)))
  if (version=="Published") {
    # Compare to the committed seven-profile table, independently of rebuilt plots.
    tab <- read_csv(file.path(base,"published_transitions.csv"),show_col_types=FALSE)
    m <- table(pair$cluster_2025, pair$cluster_2026_fixed)
    stopifnot(nrow(tab)==length(m),all(tab$hexes==m[cbind(tab$cluster_2025,tab$cluster_2026_fixed)]))
  }
  pair$version <- version
  cfg <- jsonlite::fromJSON(file.path(if(version=="Local") base else root,
    if(version=="Local") "local_paired_profiles.json" else "config/part2_cluster_interpretation.json"))$clusters
  for (d in c("2025","2026_fixed")) {
    ix <- match(pair[[paste0("cluster_",d)]],cfg$cluster)
    stopifnot(!anyNA(ix),all(pair[[paste0("concern_",d)]]==cfg$concern[ix]))
    pair[[paste0("profile_",d)]] <- cfg$profile[ix]
  }
  qa <- read_csv(output("part3/forecast_label_qa.csv"),show_col_types=FALSE)
  ready <- read_csv(output("part3/forecast_readiness.csv"),show_col_types=FALSE) %>% filter(pilot_included)
  stopifnot(nrow(ready)==2,all(ready$panel_contract_valid),all(ready$labels_valid),
    all(qa$candidate_hexes==nrow(grid)))
  qa <- qa %>% group_by(outcome_id,horizon_years) %>%
    summarise(available=sum(labels_observed),positive=sum(positive_hexes),
      events_over_windows=sum(total_events,na.rm=TRUE),.groups="drop") %>% mutate(version=version)
  stats <- tibble(version=version,grid=nrow(grid),classified=nrow(x),homes=sum(x$residential_units),
    portfolios_50_pct=if(version=="Published") NA_real_ else 100*sum(x$private_portfolio_50_units)/sum(x$ownership_observed_units),
    corporate_pct=100*sum(x$corporate_owned_units)/sum(x$ownership_observed_units),
    permits=sum(x$demo_latest_24mo),dwellings=if(version=="Published") NA_real_ else sum(x$demo_units_latest_24mo),
    filings=sum(x$eviction_cases_latest_12mo),structure=sum(x$structure_condition_recent),
    abatement=sum(x$property_abatement_recent),paired_k=nrow(cfg),paired=nrow(pair),
    moved=sum(pair$moved_fixed),higher=sum(pair$concern_rank_change>0),
    lower=sum(pair$concern_rank_change<0),lateral=sum(pair$moved_fixed & pair$concern_rank_change==0))
  stopifnot(stats$moved==stats$higher+stats$lower+stats$lateral)
  list(stats=stats,qa=qa,grid=st_drop_geometry(grid)[c("hex_id","h3_index")],
    current=x[c("version","hex_id","profile","tier","residential_units",indicators)],
    pair=select(pair,version,hex_id,profile_2025,profile_2026_fixed,concern_2025,concern_2026_fixed,moved_fixed,concern_direction))
}
runs <- lapply(setNames(names(roots),names(roots)),get_version)
collect <- function(n) bind_rows(lapply(runs,"[[",n))
grid <- runs$Consolidated$grid
for(r in runs) stopifnot(!anyDuplicated(r$grid$hex_id),all(r$grid$h3_index==grid$h3_index[match(r$grid$hex_id,grid$hex_id)]))
stats <- collect("stats")
cur <- collect("current")
paired <- collect("pair")
save_table(stats,"overview")
save_table(collect("qa"),"forecast_labels")
save_table(cur,"current_by_hex")
save_table(paired,"paired_by_hex")
save_table(count(cur,version,profile,tier,name="hexes"),"profiles")
save_table(count(cur,version,tier,name="hexes"),"tiers")
save_table(cur %>% group_by(version) %>% summarise(across(all_of(indicators),
 list(mean=mean,median=median,p90=~quantile(.x,.90)))),"indicator_distributions")
pairs <- combn(names(runs),2,simplify=FALSE)
diffs <- bind_rows(lapply(pairs,function(k) {
  a <- runs[[k[1]]]$current
  b <- runs[[k[2]]]$current
  full_join(a,b,by="hex_id",suffix=c("_from","_to")) %>%
    mutate(comparison=paste(k,collapse=" to "),shared=!is.na(profile_from) & !is.na(profile_to),
      changed=profile_from!=profile_to, direction=sign(match(tier_to,levels)-match(tier_from,levels)))
}))
versions <- diffs %>% group_by(comparison) %>% summarise(shared=sum(shared),lost=sum(is.na(profile_to)),
  added=sum(is.na(profile_from)),higher=sum(direction==1,na.rm=TRUE),
  lower=sum(direction== -1,na.rm=TRUE),lateral=sum(changed & direction==0,na.rm=TRUE),changed=sum(changed,na.rm=TRUE),
  eviction_retained=sum(profile_from=="Eviction filings" & profile_to=="Eviction filings",na.rm=TRUE))
stopifnot(all(versions$changed==versions$higher+versions$lower+versions$lateral))
save_table(versions,"current_comparisons")
save_table(count(diffs,comparison,profile_from,profile_to,name="hexes"),"profile_transitions")
save_table(filter(diffs,!shared | changed),"changed_hexes")
save_table(bind_rows(lapply(indicators,function(f) {
  diffs %>% filter(shared) %>% group_by(comparison) %>% summarise(indicator=f,
    correlation=cor(.data[[paste0(f,"_from")]],.data[[paste0(f,"_to")]]),
    mean_abs_change=mean(abs(.data[[paste0(f,"_from")]]-.data[[paste0(f,"_to")]])))
})),"indicator_agreement")
paired_cmp <- bind_rows(lapply(pairs,function(k) {
  a <- runs[[k[1]]]$pair
  b <- runs[[k[2]]]$pair
  x <- inner_join(a,b,by="hex_id")
  tibble(comparison=paste(k,collapse=" to "),shared=nrow(x),
    different_2025_tier=sum(x$concern_2025.x!=x$concern_2025.y),
    different_2026_tier=sum(x$concern_2026_fixed.x!=x$concern_2026_fixed.y),
    different_direction=sum(x$concern_direction.x!=x$concern_direction.y),
    different_2025_profile=if(k[1]=="Local")sum(x$profile_2025.x!=x$profile_2025.y) else NA_integer_,
    different_2026_profile=if(k[1]=="Local")sum(x$profile_2026_fixed.x!=x$profile_2026_fixed.y) else NA_integer_)
}))
save_table(paired_cmp,"paired_comparisons")
print(stats,width=Inf)
print(versions,width=Inf)
print(paired_cmp,width=Inf)
# Compact, projected paths for the offline review map. No address-level records.
shapes <- st_transform(readRDS("output/hex_grid.rds"),3083)
box <- st_bbox(shapes)
unit <- 950 / max(box[3]-box[1],box[4]-box[2])
paths <- vapply(st_geometry(shapes), function(poly) {
  ring <- poly[[1]]
  x <- as.integer((ring[,1]-box[1])*unit*10)/10
  y <- as.integer((box[4]-ring[,2])*unit*10)/10
  paste0("M",paste(paste(x,y,sep=","),collapse=" "),"Z")
}, character(1))
save_table(tibble(hex_id=shapes$hex_id,path=paths),"hex_shapes")
inventory <- lapply(names(roots),function(n) {
  z <- st_drop_geometry(readRDS(file.path(roots[[n]],"output/corporate_ownership_by_hex.rds")))
  stopifnot(!anyDuplicated(z$hex_id),setequal(z$hex_id,runs[[n]]$grid$hex_id))
  setNames(z[c("hex_id","residential_units")],c("hex_id",n))
})
units <- Reduce(function(x,y) full_join(x,y,by="hex_id"),inventory)
repairs <- filter(units,abs(Consolidated-Published)>1e-6) %>% mutate(added=Consolidated-Published)
stopifnot(setequal(repairs$hex_id,c(653,5108,5626,6894)),
  all(abs(units$Local-units$Consolidated)<1e-6,na.rm=TRUE),
  all(units$Consolidated[is.na(units$Local)]==0),abs(sum(repairs$added)-952)<1e-6)
save_table(repairs,"housing_repairs")
panels <- bind_rows(lapply(names(roots),function(n) {
  bind_rows(lapply(c(eviction_filings_complete_by_hex_year="eviction_cases",
    demolition_permits_by_hex_year="residential_demolition_permits"),function(column) {
      stem <- if(column=="eviction_cases") "eviction_filings_complete_by_hex_year" else "demolition_permits_by_hex_year"
      z <- read_csv(file.path(roots[[n]],"output",paste0(stem,".csv")),show_col_types=FALSE,
        col_types=cols(.default=col_skip(),hex_id=col_integer(),outcome_year=col_integer(),
          count_observed=col_logical(), !!column:=col_double()))
      stopifnot(nrow(problems(z))==0,!anyDuplicated(z[c("hex_id","outcome_year")]),setequal(z$hex_id,runs[[n]]$grid$hex_id),
        identical(is.finite(z[[column]]),z$count_observed))
      z %>% group_by(outcome_year) %>% summarise(covered=sum(count_observed),
        events=if(any(count_observed))sum(.data[[column]],na.rm=TRUE) else NA_real_,
        .groups="drop") %>% mutate(version=n,measure=column)
  }))
}))
save_table(panels,"annual_outcomes")
# The expansion has no additional mapped homes. Check that the new sparse
# cosine implementation exactly matches the archived assignments on this input.
portfolio_evidence <- function(root,name) {
  readRDS(file.path(root,"data/raw_parcels/ownership_research/landlord_mapper",paste0(name,".rds")))
}
agreement <- list()
for(year in 2024:2025) for(method in c("archived_filings","appraisal_only")) {
  key <- paste(year, method, sep="_")
  check <- function(stem) lapply(roots[c("Local","Consolidated")],portfolio_evidence,
    name=paste0(stem,"_",key))
  edges <- check("portfolio_edges")
  same <- function(items,fields) {
    a <- as.data.frame(items[[1]])
    b <- as.data.frame(items[[2]])
    stopifnot(setequal(names(a),names(b)),nrow(a)==nrow(b))
    i <- do.call(order,a[fields])
    j <- do.call(order,b[fields])
    for (nm in names(a)) if(!identical(a[[nm]][i],b[[nm]][j])) stop(key," differs for ",nm)
  }
  same(lapply(edges,"[[","records"),"row")
  same(lapply(edges,"[[","links"),c("src","row"))
  members <- check("members")
  same(members,"parcel_id")
  if(method=="archived_filings") same(check("sector_members"),"parcel_id")
  agreement[[key]] <- tibble(year=year,method=method,links=nrow(edges[[1]]$links),
    parcels=nrow(members[[1]]),all_links_and_members_identical=TRUE)
}
save_table(bind_rows(agreement),"portfolio_agreement")
