# Run after build_owner_sectors.R. Substitute one ownership input; retain seven other
# domains, production eligibility, and each analysis's own k=8 fitting method.
suppressPackageStartupMessages(library(data.table))
source("R/part2_clusters.R")
setDTthreads(4)
cache <- "data/raw_parcels/ownership_research/landlord_mapper"
out <- "output/landlord_portfolio_review"
comparison_only <- "--default-comparison" %in% commandArgs(trailingOnly=TRUE)
samples <- c("current_2026","paired_2025","paired_2026_fixed")
years <- c(2025L,2024L,2025L)
dates <- as.Date(c("2025-04-01","2026-04-01"))
owner <- "ownership_pressure_index"
production <- readRDS("output/part1/baseline_cluster_model.rds")
current <- as.data.frame(readRDS("output/part1/measurement/current_measurement.rds"))
current <- current[current$primary_cluster_eligible,]
model <- readRDS("output/part2/clusters/part2_cluster_models.rds")
paired <- lapply(dates,function(d) as.data.frame(readRDS(sprintf("output/part2/matrix/part2_analysis_matrix_%s.rds",d))))
original <- as.data.table(readRDS("output/part2/clusters/part2_cluster_assignments.rds"))[common_comparison_ready==TRUE]
inputs <- c(list(current),paired)
stopifnot(identical(current$hex_id,production$training_hex_ids),identical(paired[[1]]$hex_id,original$hex_id),
          identical(paired[[2]]$hex_id,original$hex_id))
panel <- as.data.table(readRDS("output/part2/ownership/parcel_ownership_snapshots.rds"))
observed <- panel[!is.na(hex_id) & residential_units>0,.(tax_year,parcel_id,common_owner_support,
                      known=!is.na(is_corporate_owned) & !is.na(has_financialized_owner))]
denom <- as.data.table(readRDS("output/part2/ownership/ownership_common_support_by_hex_year.rds"))
county_qa <- list()
summary_sizes <- list()
inventories <- list()
top_entities <- list()
release_check <- list()
public_groups <- list()
scores <- list()
# Keep the pre-adoption benchmark reproducible after the production default changes.
benchmark_path <- file.path(out,"three_component_reference.csv")
benchmark <- fread(benchmark_path)
stopifnot(!anyDuplicated(benchmark[,.(sample,hex_id)]))
prior <- lapply(seq_along(samples),function(i) {
  b <- benchmark[sample==samples[i]][.(inputs[[i]]$hex_id),on="hex_id"]
  stopifnot(!anyNA(b),nrow(b)==nrow(inputs[[i]]))
  b
})
methods <- c("archived_filings","appraisal_only")
private_unit_cutoffs <- c(25L,50L,75L,100L,250L)
for(method in methods) {
  yearly <- lapply(2024:2025,function(y) readRDS(file.path(cache,sprintf("members_%s_%s.rds",y,method))))
  all <- merge(rbindlist(yearly),observed,by=c("tax_year","parcel_id"))
  sectors <- rbindlist(lapply(2024:2025,function(y)
    readRDS(file.path(cache,sprintf("sector_members_%s_%s.rds",y,method)))))
  stopifnot(!anyDuplicated(sectors[,.(tax_year,parcel_id)]))
  all <- merge(all,sectors,by=c("tax_year","parcel_id"),all.x=TRUE)
  stopifnot(!anyNA(all$sector))
  all[, target := is_corporate_owned %in% TRUE | residential_units>4]
  public_names <- c("CITY OF AUSTIN","HOUSING AUTHORITY OF COA","HOUSING AUTHORITY OF THE CITY OF AUSTIN")
  marked <- merge(all[!is.na(portfolio_id)],panel[owner_names %chin% public_names,
                  .(tax_year,parcel_id,agency=ifelse(owner_names=="CITY OF AUSTIN","City","Housing Authority"))],
                  by=c("tax_year","parcel_id"))
  public <- marked[,.(agency_name_parcels=.N,agency_name_units=sum(residential_units)),
                   by=.(tax_year,agency,portfolio_id)]
  public[, selection_weight := ifelse(agency=="City",agency_name_parcels,agency_name_units)]
  public <- public[order(-selection_weight,portfolio_id),head(.SD,1L),by=.(tax_year,agency)]
  stopifnot(nrow(public)==4L, !anyDuplicated(public$portfolio_id))
  public_groups[[method]] <- public[,method:=method]
  all[, public_sensitivity_group := portfolio_id %chin% public$portfolio_id]
  if(method=="archived_filings") for(y in 2024:2025) {
    file <- if(y==2024) "owners_info_total.csv" else "owners_data_total_reduced.csv"
    old <- unique(fread(file.path(cache,file),colClasses="character",
                        select=c("situs_year","situs_pID","owner_ID","group_assign"))[
                  situs_year==as.character(y) & !is.na(group_assign),.(parcel_id=situs_pID,owner_ids=owner_ID,group_assign)])
    old <- old[, if(uniqueN(group_assign)==1L) .SD,by=parcel_id]
    check <- merge(panel[tax_year==y & source_county=="Travis" & is_corporate_owned==TRUE & n_owner_rows==1,
                         .(parcel_id,owner_ids)],old,by=c("parcel_id","owner_ids"))
    check <- merge(all[tax_year==y & !is.na(portfolio_id),.(parcel_id,portfolio_id)],check,by="parcel_id")
    stopifnot(!anyDuplicated(check$parcel_id))
    paired_count <- function(n) sum(n*(n-1)/2)
    release_check[[as.character(y)]] <- data.table(tax_year=y,matched_properties=nrow(check),
      published_pairs=paired_count(check[,.N,by=group_assign]$N),
      reconstructed_pairs=paired_count(check[,.N,by=portfolio_id]$N),
      pairs_in_both=paired_count(check[,.N,by=.(group_assign,portfolio_id)]$N))
  }
  county_qa[[method]] <- all[,.(screened_properties=sum(target),screened_units=sum(residential_units[target]),
    linked_targets=sum(target & !is.na(portfolio_id)), linked_target_units=sum(residential_units[target & !is.na(portfolio_id)]),
    targets_with_filing=sum(registry & target),target_units_with_filing=sum(residential_units[registry & target]),
    linked_receiving_only=sum(!target & !is.na(portfolio_id)),ambiguous_properties=sum(groups>1L,na.rm=TRUE)),
    by=.(method,tax_year,source_county)]
  sizes <- rbindlist(lapply(2024:2025,function(y) fread(file.path(out,sprintf("portfolios_%s_%s.csv",y,method)),
                                                        colClasses=c(anchor="character"))))
  locations <- dcast(all[!is.na(portfolio_id)], tax_year+portfolio_id~source_county,
                     value.var="residential_units",fun.aggregate=sum,fill=0)
  entities <- merge(all[!is.na(portfolio_id)],panel[,.(tax_year,parcel_id,owner_names)],
                    by=c("tax_year","parcel_id"))[is_corporate_owned==TRUE | owner_names %chin% public_names]
  entities <- entities[!is.na(owner_names),.(entity_units=sum(residential_units),entity_parcels=.N),
                       by=.(tax_year,portfolio_id,owner_names)][order(-entity_units,owner_names)]
  leaders <- entities[,.(largest_recorded_corporate_or_public_owner=first(owner_names),
                         distinct_corporate_or_public_name_sets=.N),by=.(tax_year,portfolio_id)]
  inventories[[method]] <- merge(merge(sizes,locations,by=c("tax_year","portfolio_id")),
                                 leaders,by=c("tax_year","portfolio_id"),all.x=TRUE)
  composition <- all[!is.na(portfolio_id),.(public_units=sum(residential_units[sector=="public"]),
      public_private_units=sum(residential_units[sector=="public_private"]),
      presumed_private_units=sum(residential_units[sector=="presumed_private"]),
      unresolved_units=sum(residential_units[sector=="unresolved"]),
      ownership_composition=if(uniqueN(sector)==1L) first(sector) else "multiple_sectors"),
      by=.(tax_year,portfolio_id)]
  inventory <- merge(inventories[[method]],composition,by=c("tax_year","portfolio_id"))
  stopifnot(nrow(inventory)==nrow(sizes),all(abs(inventory[, public_units+public_private_units+
        presumed_private_units+unresolved_units-units])<1e-7))
  inventories[[method]] <- inventory
  top_ids <- sizes[order(-units),head(portfolio_id,5L),by=tax_year]$V1
  top_entities[[method]] <- entities[portfolio_id %chin% top_ids,head(.SD,10L),
                                    by=.(tax_year,portfolio_id)][,method:=method]
  summary_sizes[[method]] <- sizes[,.(portfolios=.N,properties=sum(properties),units=sum(units),
    median_properties=median(properties),median_units=median(units),p90_units=quantile(units,.9),
    max_properties=max(properties),max_units=max(units),cross_county=sum(counties>1),
    properties_10plus=sum(properties>=10),units_100plus=sum(units>=100),
    one_property_100plus_units=sum(properties==1 & units>=100)),by=.(tax_year,method)]
  for(i in seq_along(samples)){
    rows <- all[tax_year==years[i] & if(i==1L) known else common_owner_support]
    z <- rows[,.(units=sum(residential_units),corporate_share=100*weighted.mean(is_corporate_owned,residential_units),
      private_corporate_share=100*weighted.mean(is_corporate_owned & sector=="presumed_private",residential_units),
      public_unit_share=100*weighted.mean(sector=="public",residential_units),
      partnership_unit_share=100*weighted.mean(sector=="public_private",residential_units),
      private_unit_share=100*weighted.mean(sector=="presumed_private",residential_units),
      unresolved_sector_share=100*weighted.mean(sector=="unresolved",residential_units),
      private_properties_10=100*sum(residential_units[which(sector=="presumed_private" &
        sector_portfolio_properties>=10)])/sum(residential_units),
      properties_10=100*sum(residential_units[which(portfolio_properties>=10)])/sum(residential_units),
      properties_10_excluding_two_public_groups=100*sum(residential_units[which(portfolio_properties>=10 &
        !public_sensitivity_group)])/sum(residential_units),
      units_100=100*sum(residential_units[which(portfolio_units>=100)])/sum(residential_units),
      units_100_excluding_two_public_groups=100*sum(residential_units[which(portfolio_units>=100 &
        !public_sensitivity_group)])/sum(residential_units),
      unresolved_target_share=100*sum(residential_units[target & is.na(portfolio_id)])/sum(residential_units)),
      by=hex_id]
    private_rows <- rows[sector=="presumed_private" & !is.na(sector_portfolio_units)]
    for(cutoff in private_unit_cutoffs) {
      numerators <- private_rows[sector_portfolio_units>=cutoff,.(homes=sum(residential_units)),by=hex_id]
      column <- paste0("private_units_",cutoff)
      z[, (column):=0.0]
      z[numerators,on="hex_id",(column):=100*i.homes/units]
    }
    z <- z[.(inputs[[i]]$hex_id),on="hex_id"]
    d <- if(i==1L) current else denom[tax_year==years[i]][.(z$hex_id),on="hex_id"]
    stopifnot(identical(z$hex_id,inputs[[i]]$hex_id),
              all(abs(z$private_unit_share+z$public_unit_share+z$partnership_unit_share+z$unresolved_sector_share-100)<1e-8),
              all(z$private_corporate_share<=z$corporate_share+1e-8),
              isTRUE(all.equal(z$units,if(i==1L) d$ownership_observed_units else d$common_units)),
              isTRUE(all.equal(z$corporate_share,d$pct_corporate_units)))
    z[, `:=`(method=method,sample=samples[i],published=prior[[i]]$prior_index)]
    scores[[paste(method,i)]] <- z
  }
}
hex <- rbindlist(scores)
if(!comparison_only) {
  fwrite(rbindlist(county_qa),file.path(out,"county_coverage.csv"))
  fwrite(rbindlist(summary_sizes),file.path(out,"portfolio_summary.csv"))
  fwrite(rbindlist(inventories)[order(tax_year,method,-units)],file.path(out,"portfolio_sizes.csv"))
  fwrite(rbindlist(top_entities),file.path(out,"largest_group_entities.csv"))
  fwrite(rbindlist(release_check),file.path(out,"archived_assignment_check.csv"))
  fwrite(rbindlist(public_groups),file.path(out,"public_group_sensitivity.csv"))
  fwrite(hex,file.path(out,"hex_indicators.csv"))
}
variants <- c("published","corporate_share","archived_filings_properties_10","archived_filings_units_100",
              "archived_filings_properties_10_excluding_two_public_groups",
              "archived_filings_units_100_excluding_two_public_groups",
              "appraisal_only_properties_10","appraisal_only_units_100","private_corporate_share",
              "archived_filings_private_properties_10","archived_filings_private_units_100",
              "appraisal_only_private_properties_10","appraisal_only_private_units_100")
additional_cutoffs <- setdiff(private_unit_cutoffs,100L)
threshold_variants <- as.vector(outer(methods,additional_cutoffs,paste,sep="_private_units_"))
variants <- c(variants,threshold_variants)
if(comparison_only) variants <- c("published","corporate_share","private_corporate_share",
                                   "archived_filings_private_units_100","archived_filings_private_units_50")
own_score <- function(v,s) {
  m <- if(startsWith(v,"appraisal_only")) "appraisal_only" else "archived_filings"
  column <- sub("^(archived_filings|appraisal_only)_","",v)
  hex[method==m & sample==s][[column]]
}
published <- list(paste0("C",production$training_assignment),original$cluster_2025,original$cluster_2026_fixed)
fits <- list(published=lapply(prior,function(x) x$prior_cluster))
fit_current <- function(df) {
  z <- scale(as.matrix(df[production$features]))
  set.seed(50)
  kmeans(z,centers=production$k,nstart=100L,iter.max=500L,algorithm="Lloyd")
}
stopifnot(identical(paste0("C",fit_current(current)$cluster),published[[1]]),
          identical(model$baseline$cluster,published[[2]]),
          identical(part2_cluster_assign(part2_cluster_apply_scaling(paired[[2]],model$scaling),
                                         model$baseline$centers)$cluster,published[[3]]))
for(v in variants[-1]){
  message("Fitting ",v)
  df <- inputs
  for(i in seq_along(df)) df[[i]][[owner]] <- own_score(v,samples[i])
  cf <- fit_current(df[[1]])
  sc <- part2_cluster_fit_scaling(df[[2]],model$features,dates[1])
  z1 <- part2_cluster_apply_scaling(df[[2]],sc)
  z2 <- part2_cluster_apply_scaling(df[[3]],sc)
  # Every worker receives an explicit production seed and returns a small fitted model.
  pf <- parallel::mclapply(model$optimizer_seeds,function(seed)
    part2_cluster_kmeans(z1,model$k,seed,nstart=100L,iter_max=500L),mc.cores=4L)
  best <- pf[[which.min(vapply(pf,function(f) f$tot.withinss,numeric(1)))]]
  fits[[v]] <- list(paste0("C",cf$cluster),best$cluster,part2_cluster_assign(z2,best$centers)$cluster)
}
selected <- "archived_filings_private_units_50"
for(i in seq_along(samples)) {
  stopifnot(isTRUE(all.equal(own_score(selected,samples[i]),inputs[[i]][[owner]],tolerance=1e-12)),
            identical(fits[[selected]][[i]],published[[i]]))
}
align_to <- function(reference,candidate) {
  m <- part2_cluster_align(reference,candidate)$mapping
  setNames(m$aligned_cluster,m$candidate_cluster)
}
raw <- movement <- list()
profile <- lapply(prior[1:2],function(x) {
  labels <- unique(x[,.(prior_cluster,prior_profile)])
  stopifnot(!anyDuplicated(labels$prior_cluster))
  setNames(labels$prior_profile,labels$prior_cluster)
})
for(v in variants){
  group <- fits[[v]]
  references <- c("published","corporate_share")
  if(startsWith(v,"archived_filings_")) {
    extra <- if(endsWith(v,"excluding_two_public_groups")) sub("_excluding_two_public_groups$","",v) else
      sub("^archived_filings_","appraisal_only_",v)
    references <- c(references,extra)
  }
  if(grepl("_(private_properties_10|private_units_100)$",v))
    references <- unique(c(references,"private_corporate_share",sub("_private_","_",v)))
  if(v %in% threshold_variants)
    references <- unique(c(references,"private_corporate_share",sub("[0-9]+$","100",v)))
  for(ref in intersect(references,variants)){
    base <- fits[[ref]]
    # Learn paired label correspondence only at the earlier date.
    maps <- list(align_to(base[[1]],group[[1]]),align_to(base[[2]],group[[2]]))
    to_published <- list(align_to(prior[[1]]$prior_cluster,base[[1]]),
                         align_to(prior[[2]]$prior_cluster,base[[2]]))
    for(i in seq_along(samples)){
      period <- if(i==1L) 1L else 2L
      mapped <- unname(maps[[period]][group[[i]]])
      profile_names <- profile[[period]][to_published[[period]]]
      names(profile_names) <- names(to_published[[period]])
      raw[[paste(v,ref,i)]] <- data.table(variant=v,reference=ref,sample=samples[i],hex_id=inputs[[i]]$hex_id,
        cluster_before=base[[i]],cluster_after=mapped,profile_before=unname(profile_names[base[[i]]]),
        profile_after=unname(profile_names[mapped]),indicator_before=own_score(ref,samples[i]),
        indicator_after=own_score(v,samples[i]))
    }
    a <- base[[2]]!=base[[3]]
    b <- group[[2]]!=group[[3]]
    movement[[paste(v,ref)]] <- data.table(variant=v,reference=ref,hexes=length(a),baseline_movers=sum(a),
                                    movers=sum(b),new_movers=sum(!a & b),ceased_moving=sum(a & !b))
  }
}
cells <- rbindlist(raw)
res <- cells[,.(hexes=.N,changed=sum(cluster_before!=cluster_after),
                changed_pct=100*mean(cluster_before!=cluster_after),
                ari=part2_cluster_ari(cluster_before,cluster_after),
                indicator_pearson=cor(indicator_before,indicator_after)),by=.(variant,reference,sample)]
default_results <- res[variant==selected & reference %chin% c("corporate_share","private_corporate_share",
                                                               "archived_filings_private_units_100","published")]
default_results[, comparison:=fcase(reference=="published","Prior three-component index",
  reference=="corporate_share","Corporate share", reference=="private_corporate_share","Private corporate share",
  default="Private portfolios with at least 100 units")]
default_results[, default_share_pct:=vapply(sample,function(s) {
  x <- hex[method=="archived_filings" & sample==s]
  weighted.mean(x$private_units_50,x$units)
},numeric(1))]
default_results[, comparison_mean:=mapply(function(ref,s) {
  x <- hex[method=="archived_filings" & sample==s]
  weighted.mean(own_score(ref,s),x$units)
},reference,sample)]
default_results <- merge(default_results,rbindlist(movement)[variant==selected,
  .(reference,comparison_temporal_movers=baseline_movers,default_temporal_movers=movers)],by="reference",all.x=TRUE)
fwrite(default_results,file.path(out,"ownership_default_comparison.csv"))
alternatives <- c(private_100="archived_filings_private_units_100", corporate="corporate_share",
                  private_corporate="private_corporate_share")
by_hex <- lapply(seq_along(samples),function(i) {
  data.table(sample=samples[i],hex_id=inputs[[i]]$hex_id,default_cluster=published[[i]],
             private_50_share=own_score(selected,samples[i]))
})
for (field in names(alternatives)) {
  variant_id <- alternatives[[field]]
  other <- fits[[variant_id]]
  # Label the comparison fits in the production model's cluster numbers.
  maps <- list(align_to(published[[1]],other[[1]]),align_to(published[[2]],other[[2]]))
  for (i in seq_along(samples)) {
    labels <- unname(maps[[if(i==1L) 1L else 2L]][other[[i]]])
    stopifnot(sum(labels != published[[i]]) ==
                default_results[reference==variant_id & sample==samples[i],changed])
    set(by_hex[[i]],j=paste0(field,"_cluster"),value=labels)
    set(by_hex[[i]],j=paste0(field,"_share"),value=own_score(variant_id,samples[i]))
  }
}
fwrite(rbindlist(by_hex),file.path(out,"ownership_default_by_hex.csv"))
if(!comparison_only) {
fwrite(res,file.path(out,"cluster_comparison.csv"))
fwrite(rbindlist(movement),file.path(out,"paired_movement.csv"))
fwrite(cells,file.path(out,"hex_cluster_comparison.csv"))
fwrite(cells[,.N,by=.(variant,reference,sample,cluster_before,cluster_after,profile_before,profile_after)],
       file.path(out,"profile_transitions.csv"))

map_data <- cells[reference=="corporate_share" & sample=="current_2026" &
                    variant %chin% c("archived_filings_properties_10","archived_filings_units_100"),
             .(hex_id,variant,changed=cluster_before!=cluster_after)]
map_data[, panel := ifelse(variant=="archived_filings_units_100",
                            "Portfolios with at least 100 units","Portfolios with at least 10 properties")]
map_data[, status := ifelse(changed,"Different cluster","Same cluster")]
grid <- sf::st_as_sf(readRDS("output/hex_grid.rds"))
map <- merge(grid["hex_id"],as.data.frame(map_data),by="hex_id")
chart <- ggplot2::ggplot(map) + ggplot2::geom_sf(ggplot2::aes(fill=status),colour=NA) +
  ggplot2::facet_wrap(~panel,nrow=1) +
  ggplot2::scale_fill_manual(values=c("Same cluster"="#c8d2d4","Different cluster"="#a43515"),name=NULL) +
  ggplot2::labs(title="Where portfolio size changes the current cluster assignment",
                subtitle="Compared with corporate unit share on the same April 2026 Austin hexes",
                caption="Each model uses the same seven other inputs. Cluster labels are aligned by maximum overlap.") +
  ggplot2::coord_sf(datum=NA) + ggplot2::theme_void(base_size=12) +
  ggplot2::theme(legend.position="bottom",plot.title.position="plot",plot.caption.position="plot",
                 plot.caption=ggplot2::element_text(hjust=0),
                 plot.margin=ggplot2::margin(12,16,12,16))
ggplot2::ggsave(file.path(out,"current_cluster_changes.png"),chart,width=9,height=6.8,dpi=170,bg="white")

private_map <- cells[reference==sub("_private_","_",variant) & sample=="current_2026" &
    variant %chin% c("archived_filings_private_units_100","archived_filings_private_properties_10"),
    .(hex_id,panel=ifelse(variant=="archived_filings_private_units_100",
                          "Portfolios with at least 100 units","Portfolios with at least 10 properties"),
      status=ifelse(cluster_before!=cluster_after,"Different cluster","Same cluster"))]
private_chart <- chart
private_chart$data <- merge(grid["hex_id"],as.data.frame(private_map),by="hex_id")
private_chart <- private_chart + ggplot2::labs(title="Where separating public and private owners changes clusters",
    subtitle="Presumed-private portfolios compared with all owners at the same threshold, April 2026")
ggplot2::ggsave(file.path(out,"private_cluster_changes.png"),private_chart,width=9,height=6.8,dpi=170,bg="white")

files <- c(benchmark_path,"config/ownership_sector_rules.csv","config/ownership_tepp_travis_2024.csv",
  "config/ownership_tepp_parcel_reviews.csv",
  file.path(cache,as.vector(outer(2024:2025,methods,function(year,method) sprintf("sector_members_%s_%s.rds",year,method)))),
  file.path(cache,c("owners_info_total.csv","owners_data_total_reduced.csv","final_output_helper_functions.R")),
  "output/part2/ownership/parcel_ownership_snapshots.rds","output/part1/measurement/current_measurement.rds",
  "output/part1/baseline_cluster_model.rds","output/part2/clusters/part2_cluster_models.rds",
  "output/part2/clusters/part2_cluster_assignments.rds",sprintf("output/part2/matrix/part2_analysis_matrix_%s.rds",dates))
fwrite(data.table(path=files,sha256=vapply(files,digest::digest,"",algo="sha256",file=TRUE)),
       file.path(out,"input_hashes.csv"))

inventory <- fread(file.path(out,"portfolio_sizes.csv"))[method=="archived_filings"]
portfolio_chart <- ggplot2::ggplot(inventory,ggplot2::aes(properties,units)) +
  ggplot2::geom_bin_2d(bins=34) +
  ggplot2::geom_vline(xintercept=10,linetype="dashed",colour="#aa4d2b") +
  ggplot2::geom_hline(yintercept=100,linetype="dashed",colour="#aa4d2b") +
  ggplot2::facet_wrap(~tax_year,nrow=1) +
  ggplot2::scale_x_log10(breaks=c(1,10,100,1000),labels=scales::label_comma()) +
  ggplot2::scale_y_log10(breaks=c(1,10,100,1000,10000),labels=scales::label_comma()) +
  ggplot2::scale_fill_gradient(low="#b1cbcd",high="#194e59",transform="log10",
                               breaks=c(1,10,100,1000),labels=scales::label_comma()) +
  ggplot2::labs(title="How many homes are in a landlord portfolio?",
    subtitle="Reconstructed holdings on Austin EWS parcels, by appraisal year",
    x="Properties per portfolio",y="Estimated housing units per portfolio",fill="Portfolios",
    caption="Dashed lines mark the 10-property and 100-unit thresholds used in the cluster comparison. Both axes use a log scale.") +
  ggplot2::theme_minimal(base_size=12) +
  ggplot2::theme(panel.grid.minor=ggplot2::element_blank(),legend.position="bottom",
                 plot.title.position="plot",plot.caption=ggplot2::element_text(hjust=0))
ggplot2::ggsave(file.path(out,"portfolio_sizes.png"),portfolio_chart,width=9,height=5.2,dpi=170,bg="white")
}
