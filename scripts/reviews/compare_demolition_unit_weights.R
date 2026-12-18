# Sensitivity run. Reads the archived permit-count model and reconstructed windows, and
# writes exclusively to the sensitivity directory. Run estimate_demolition_units.py first.
suppressPackageStartupMessages({library(dplyr); library(readr)})
source("R/part2_event_scoring.R")
source("R/part2_clusters.R")
root <- "output/demolition_unit_sensitivity"
save_table <- function(df, name) write_csv(df, file.path(root, paste0(name,".csv")))
events <- read_csv(file.path(root,"permit_unit_estimates.csv"), show_col_types = FALSE,
  col_types=cols(hex_id=col_integer(),master_permit=col_character()))
events$permit_weight <- 1
events$reviewed_except_santa <- ifelse(events$permit_id=="2025-160284 BP",1,events$reviewed_weight)
dates <- as.Date(c("2025-04-01", "2026-04-01"))
index <- "demolition_pressure_index"
components <- part2_event_components(index)
baseline_file <- function(path) file.path(root, "permit_baseline", path)
domain <- readRDS(baseline_file("output/part2/demolitions/demolition_features_paired.rds"))
production <- readRDS(baseline_file("output/part1/baseline_cluster_model.rds"))
cur <- readRDS(baseline_file("output/part1/measurement/current_measurement.rds")) |> filter(primary_cluster_eligible)
current_labels <- read_csv(baseline_file("config/amenity_cluster_labels.csv"),show_col_types=FALSE)
current_profile <- setNames(current_labels$tentative_name,paste0("C",current_labels$cluster))
pair_model <- readRDS(baseline_file("output/part2/clusters/part2_cluster_models.rds"))
paired <- lapply(dates,function(date) readRDS(file.path(baseline_file("output/part2/matrix"),paste0("part2_analysis_matrix_",date,".rds"))))
pair_labels <- jsonlite::fromJSON(baseline_file("config/part2_cluster_interpretation.json"))$clusters
pair_profile <- setNames(pair_labels$short_label, pair_labels$cluster)
pair_actual <- readRDS(baseline_file("output/part2/clusters/part2_cluster_assignments.rds")) |> filter(common_comparison_ready)
stopifnot(identical(cur$hex_id,production$training_hex_ids),identical(paired[[1]]$hex_id,pair_actual$hex_id),
          identical(paired[[2]]$hex_id,pair_actual$hex_id),!anyDuplicated(events$permit_id))

weighted_components <- function(date, weight) {
  x <- domain[domain$analysis_as_of_date==date,]
  get_window <- function(start,end) {
    totals <- events |> filter(spatial_status=="mapped_current_city_study_hex", issue_date >= start, issue_date <= end) |>
      group_by(hex_id) |> summarise(all=sum(.data[[weight]]),total=sum(.data[[weight]][total_demo_flag]),.groups="drop")
    totals <- totals[match(x$hex_id,totals$hex_id),]
    totals$all <- coalesce(totals$all,0)
    totals$total <- coalesce(totals$total,0)
    totals
  }
  start <- unique(x$demolition_recent_window_start)
  recent <- get_window(start,date)
  prev <- get_window(unique(x$demolition_previous_window_start),start-1)
  x$recent_weight <- ifelse(x$demo_recent_count_available,recent$all,NA_real_)
  x$previous_weight <- ifelse(x$demo_previous_count_available,prev$all,NA_real_)
  x$total_weight <- ifelse(x$demo_recent_count_available,recent$total,NA_real_)
  ok <- x$demolition_comparison_ready
  x$demo_recent_density <- ifelse(ok,recent$all/x$area_km2,NA_real_)
  x$demo_trend_positive <- ifelse(ok,pmax(log1p(recent$all)-log1p(prev$all),0),NA_real_)
  x$demo_total_recent_density <- ifelse(ok,recent$total/x$area_km2,NA_real_)
  if(weight=="permit_weight") {
    stopifnot(isTRUE(all.equal(x$recent_weight, x$demo_latest_24mo)),
              isTRUE(all.equal(x$previous_weight,x$demo_previous_24mo)),isTRUE(all.equal(x$total_weight,x$demo_total_latest_24mo)))
  }
  x
}
bounds <- list()
score <- function(x,reference,tag) {
  s <- part2_fit_event_scaling(reference,components,index,unique(reference$analysis_as_of_date))
  bounds[[tag]] <<- mutate(s$bounds, scoring = tag)
  part2_apply_event_scaling(x,s)$features
}
compare <- function(base, x, original, groups, labels, weight, sample, counts) {
  aligned <- part2_cluster_align(original,groups)$aligned_cluster
  tibble(hex_id=base$hex_id,weight=weight,sample=sample,score_before=base[[index]],
    score_weighted=x[[index]],profile_before=unname(labels[original]),
    profile_weighted=unname(labels[aligned]), recent_permits=counts$demo_latest_24mo,
    previous_permits=counts$demo_previous_24mo,recent_weight=counts$recent_weight,
    previous_weight=counts$previous_weight,total_flagged_weight=counts$total_weight)
}
weights <- c("permit_weight","field_weight","reviewed_weight","area_test_weight","reviewed_except_santa")
result <- list(); movement <- list(); profile_centers <- list()
for (w in weights) {
  full <- lapply(dates,weighted_components,weight=w)
  cscore <- score(full[[2]],full[[2]],paste0(w,"_current"))
  cscore <- cscore[match(cur$hex_id,cscore$hex_id),]
  cx <- cur
  cx[[index]] <- cscore[[index]]
  cz <- scale(as.matrix(cx[production$features]))
  set.seed(50)
  cf <- kmeans(cz,centers=8,nstart=100,iter.max=500,algorithm="Lloyd")
  baseline <- paste0("C",production$training_assignment)
  if(w=="permit_weight") stopifnot(isTRUE(all.equal(cur[[index]],cx[[index]])),identical(paste0("C",cf$cluster),baseline))
  result[[paste0(w,"_current")]] <- compare(cur,cx,baseline,paste0("C",cf$cluster),current_profile,w,"April 2026 current",cscore)
  current_map <- part2_cluster_align(baseline,paste0("C",cf$cluster))$mapping
  for(j in which(!is.na(current_labels$profile_anchor))) {
    peak <- which.max(cf$centers[,current_labels$profile_anchor[j]])
    matched <- current_map$aligned_cluster[match(paste0("C",peak),current_map$candidate_cluster)]
    stopifnot(matched==paste0("C",current_labels$cluster[j]))
  }
  profile_centers[[w]] <- data.frame(weight=w,profile=unname(current_profile[current_map$aligned_cluster]),
    cf$centers[as.integer(sub("C","",current_map$candidate_cluster)),,drop=FALSE],row.names=NULL)
  raw <- lapply(full,function(x) score(x,full[[1]],paste0(w,"_paired")))
  px <- paired
  for(i in 1:2) {
    raw[[i]] <- raw[[i]][match(px[[i]]$hex_id,raw[[i]]$hex_id),]
    px[[i]][[index]] <- raw[[i]][[index]]
    if(w=="permit_weight") stopifnot(isTRUE(all.equal(px[[i]][[index]],paired[[i]][[index]])))
  }
  pscale <- part2_cluster_fit_scaling(px[[1]],pair_model$features,dates[1])
  z <- lapply(px,part2_cluster_apply_scaling,scaling=pscale)
  # Match the published 20-seed optimizer for 2025. The temporal comparison
  # applies the same 2025 centers and standardization at both dates.
  fits <- lapply(pair_model$optimizer_seeds,function(seed) part2_cluster_kmeans(z[[1]],8L,seed,nstart=100L,iter_max=500L))
  best <- fits[[which.min(vapply(fits,function(f) f$tot.withinss,numeric(1)))]]
  later <- part2_cluster_assign(z[[2]],best$centers)$cluster
  previous <- pair_actual$cluster_2025
  mapping <- part2_cluster_align(previous,best$cluster)$mapping
  lab <- setNames(mapping$aligned_cluster,mapping$candidate_cluster)
  if(w=="permit_weight") stopifnot(identical(best$cluster,previous),identical(later,pair_actual$cluster_2026_fixed))
  for(i in 1:2) {
    original <- if(i==1) previous else pair_actual$cluster_2026_fixed
    group <- if(i==1) best$cluster else later
    t <- tibble(hex_id=px[[i]]$hex_id,weight=w,sample=if(i==1)"April 2025 paired" else "April 2026 paired fixed",
      score_before=paired[[i]][[index]],score_weighted=px[[i]][[index]],
      profile_before=unname(pair_profile[original]),profile_weighted=unname(pair_profile[lab[group]]),
      recent_permits=raw[[i]]$demo_latest_24mo,previous_permits=raw[[i]]$demo_previous_24mo,
      recent_weight=raw[[i]]$recent_weight,previous_weight=raw[[i]]$previous_weight,total_flagged_weight=raw[[i]]$total_weight)
    result[[paste0(w,"_paired",i)]] <- t
  }
  movement[[w]] <- tibble(weight=w,hexes=length(later), temporal_movers=sum(best$cluster!=later),
    newly_moving=sum(!pair_actual$moved_fixed & best$cluster!=later),ceased_moving=sum(pair_actual$moved_fixed & best$cluster==later))
}
cells <- bind_rows(result)
is_demo <- function(p) p %in% c("Demolition permits","Demolition-Permit Concentration")
summary <- cells |> group_by(weight,sample) |> summarise(hexes=n(),recent=sum(recent_weight),previous=sum(previous_weight),
    total_flagged=sum(total_flagged_weight),mean_score=mean(score_weighted),
    correlation=cor(score_before,score_weighted),active_correlation=cor(score_before[recent_permits>0],score_weighted[recent_permits>0]),
    changes=sum(profile_before!=profile_weighted),ari=part2_cluster_ari(profile_before,profile_weighted),
    demolition_hexes=sum(is_demo(profile_weighted)),entered=sum(!is_demo(profile_before)&is_demo(profile_weighted)),
    left=sum(is_demo(profile_before)&!is_demo(profile_weighted)),.groups="drop")
save_table(bind_rows(profile_centers),"current_profile_centers")
save_table(summary,"model_comparison")
save_table(cells,"hex_comparison")
save_table(bind_rows(movement),"paired_movements")
save_table(bind_rows(bounds),"component_bounds")
save_table(cells |> count(weight,sample,profile_before,profile_weighted,name="hexes"),"profile_transitions")
santa <- events |> filter(permit_id=="2025-160284 BP")
stopifnot(nrow(santa)==1,santa$reviewed_weight==60)
save_table(filter(cells,hex_id==santa$hex_id),"santa_rita_hex")
save_table(events |> filter(issue_date>=as.Date("2024-04-02"),issue_date<=dates[2],spatial_status=="mapped_current_city_study_hex",
  hex_id %in% cur$hex_id) |> group_by(method) |> summarise(permits=n(),reported_missing_or_zero=sum(is.na(reported_units)|reported_units==0),
  field_units=sum(field_weight),reviewed_units=sum(reviewed_weight),area_test_units=sum(area_test_weight),.groups="drop"),"recent_evidence")
print(summary |> filter(sample=="April 2026 current"),width=Inf)
print(bind_rows(movement))

# Round only for plotting so the reader can see overlapping scores. Exclude
# shared zeros from the plot and retain them in all published summary metrics.
plot_cells <- cells |> filter(sample=="April 2026 current",weight=="reviewed_weight",recent_permits>0)
dots <- plot_cells |> count(permit_score=round(score_before),unit_score=round(score_weighted),name="hexes")
plot <- ggplot2::ggplot(dots,ggplot2::aes(permit_score,unit_score)) +
  ggplot2::geom_abline(slope=1,intercept=0,color="grey63",linetype="dashed") +
  ggplot2::geom_point(ggplot2::aes(size=hexes),fill="#367b89",alpha=.67,shape=21,color="white",stroke=.3) +
  ggplot2::geom_point(data=filter(plot_cells,hex_id %in% c(5116,6169)),
    ggplot2::aes(x=score_before,y=score_weighted),inherit.aes=FALSE,
    size=3.3,shape=21,fill=NA,color="#55392a",stroke=.9) +
  ggplot2::scale_size_area(max_size=10,breaks=c(1,10,50),name="Hexes") +
  ggplot2::annotate("segment",x=82,xend=99,y=96,yend=100,color="#55392a") +
  ggplot2::annotate("text",x=81,y=96,label="Santa Rita Courts",hjust=1,color="#55392a",size=3.4) +
  ggplot2::annotate("segment",x=29,xend=33,y=70,yend=63,color="#55392a") +
  ggplot2::annotate("text",x=29,y=73,label="Cedar Avenue",color="#55392a",size=3.4) +
  ggplot2::coord_equal(xlim=c(0,100),ylim=c(0,100)) +
  ggplot2::labs(title="How unit weighting changes demolition scores",
    subtitle=sprintf("%s eligible Austin hexes with a recent demolition permit, April 2026",nrow(plot_cells)),
    x="Score using permits",y="Score using estimated dwellings",
    caption="Each dot groups hexes with the same pair of scores rounded to the nearest point.") +
  ggplot2::theme_minimal(base_size=12) +
  ggplot2::theme(panel.grid.minor=ggplot2::element_blank(),plot.title=ggplot2::element_text(face="bold"),
    plot.title.position="plot",legend.position="bottom",plot.caption=ggplot2::element_text(hjust=0))
ggplot2::ggsave(file.path(root,"current_score_comparison.png"),plot,width=7,height=6.1,dpi=170,bg="white")
