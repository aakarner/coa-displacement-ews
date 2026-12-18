# Run from the repository root after python3 scripts/audits/eviction_repeat_windows.py.
suppressPackageStartupMessages(library(dplyr))
source("R/part2_index_scoring.R")
source("R/part2_clusters.R")

root <- "output/eviction_repeat_clusters"
args <- commandArgs(trailingOnly=TRUE)
stopifnot(length(args)==0L || identical(args, "--full-weight"))
full_weight <- length(args)>0L
out <- if (full_weight) file.path(root,"full_weight") else root
dir.create(out, showWarnings=FALSE)
write_result <- function(x, file) readr::write_csv(x, file.path(out, file))
dates <- as.Date(c("2025-04-01", "2026-04-01"))
groups <- c("no_prior_match", "detected_repeat", "ambiguous")
indices <- paste0(groups, "_index")
index <- "eviction_pressure_index"
parts <- part2_index_components(index)
counts <- read.csv(file.path(root, "filing_counts_by_hex.csv"))
domain <- readRDS("output/part2/evictions/eviction_features_paired.rds")
stopifnot(!anyDuplicated(counts[c("cutoff","hex_id")]),
          nrow(domain) == nrow(counts))
domain <- left_join(domain, mutate(counts, cutoff=as.Date(cutoff)),
                    by=c("analysis_as_of_date"="cutoff","hex_id"), relationship="one-to-one")
cols <- function(window) paste(window, groups, sep="_")
equal <- function(a, b) isTRUE(all.equal(a, b, tolerance=1e-10, check.attributes=FALSE))
stopifnot(equal(rowSums(domain[cols("recent")]), domain$eviction_cases_latest_12mo),
          equal(rowSums(domain[cols("previous")]), domain$eviction_cases_previous_12mo))

current_model <- readRDS("output/part1/baseline_cluster_model.rds")
pair_model <- readRDS("output/part2/clusters/part2_cluster_models.rds")
inputs <- c(list(filter(readRDS("output/part1/measurement/current_measurement.rds"), primary_cluster_eligible)),
            lapply(dates, function(day) readRDS(sprintf("output/part2/matrix/part2_analysis_matrix_%s.rds", day))))
names(inputs) <- c("current_2026", "paired_2025", "paired_2026")
support <- lapply(c(dates[2],dates), function(day) filter(domain, analysis_as_of_date == day))
actual <- filter(readRDS("output/part2/clusters/part2_cluster_assignments.rds"), common_comparison_ready)
stopifnot(identical(inputs[[1]]$hex_id, current_model$training_hex_ids),
          identical(inputs[[2]]$hex_id,actual$hex_id), identical(inputs[[3]]$hex_id,actual$hex_id))

# Calibrate on all hexes with observed domain rates, before cluster eligibility.
# Split and recombined rates use exactly the same level and signed change recipe.
component_bounds <- list()
for (group in c("all", groups)) {
  components <- lapply(support, function(x) {
    recent <- if (group == "all") rowSums(x[cols("recent")]) else x[[paste0("recent_",group)]]
    previous <- if (group == "all") rowSums(x[cols("previous")]) else x[[paste0("previous_",group)]]
    result <- data.frame(analysis_as_of_date=x$analysis_as_of_date)
    result[[parts[1]]] <- 100 * recent / x$eviction_rate_units_denominator
    result[[parts[2]]] <- 100 * (recent - previous) / x$eviction_rate_units_denominator
    result
  })
  for (i in seq_along(inputs)) {
    if (i <= 2L) {
      bounds <- part2_fit_index_scaling(components[[i]], parts, index, unique(components[[i]]$analysis_as_of_date))
      component_bounds[[paste(i,group)]] <- mutate(bounds$bounds, sample=names(inputs)[i], filing_group=group)
    }
    scored <- part2_apply_index_scaling(components[[i]], bounds)$features
    rows <- match(inputs[[i]]$hex_id, support[[i]]$hex_id)
    stopifnot(!anyNA(rows))
    if (group == "all") {
      stopifnot(equal(scored[[index]][rows], inputs[[i]][[index]]))
      inputs[[i]]$all_filing_rate <- scored[[parts[1]]][rows]
    } else {
      inputs[[i]][[paste0(group,"_index")]] <- scored[[index]][rows]
      inputs[[i]][[paste0(group,"_rate")]] <- scored[[parts[1]]][rows]
    }
  }
}
write_result(bind_rows(component_bounds), "component_bounds.csv")

expand_features <- function(features) {
  unlist(lapply(features, function(f) if (f == index) indices else f), use.names=FALSE)
}
current_features <- expand_features(current_model$features)
pair_features <- expand_features(pair_model$features)
pair_scale <- part2_cluster_fit_scaling(inputs[[2]], pair_features, dates[1])
z <- list(scale(as.matrix(inputs[[1]][current_features])),
          part2_cluster_apply_scaling(inputs[[2]], pair_scale),
          part2_cluster_apply_scaling(inputs[[3]], pair_scale))
current_scale <- list(center=attr(z[[1]],"scaled:center"), scale=attr(z[[1]],"scaled:scale"))
# Squared Euclidean distances give each of the three eviction axes one third weight.
axis_multiplier <- if (full_weight) 1 else 1/sqrt(length(indices))
for (i in seq_along(z)) z[[i]][,indices] <- z[[i]][,indices] * axis_multiplier

current_fit <- function(matrix) {
  set.seed(50L)
  kmeans(matrix, centers=current_model$k, nstart=100L, iter.max=500L, algorithm="Lloyd")
}
base_current <- paste0("C",current_model$training_assignment)
base_z <- lapply(inputs[2:3], part2_cluster_apply_scaling, scaling=pair_model$scaling)
stopifnot(identical(paste0("C",current_fit(scale(as.matrix(inputs[[1]][current_model$features])))$cluster),
                    base_current),
          identical(part2_cluster_assign(base_z[[1]],pair_model$baseline$centers)$cluster, actual$cluster_2025),
          identical(part2_cluster_assign(base_z[[2]],pair_model$baseline$centers)$cluster, actual$cluster_2026_fixed),
          identical(part2_cluster_assign(base_z[[2]],pair_model$later_refit_aligned_centers)$cluster,
                    actual$cluster_2026_refit_aligned))
best_paired_fit <- function(matrix) {
  fits <- parallel::mclapply(pair_model$optimizer_seeds, function(seed)
    part2_cluster_kmeans(matrix, pair_model$k, seed, nstart=100L, iter_max=500L), mc.cores=4L)
  fits[[which.min(vapply(fits, function(fit) fit$tot.withinss, numeric(1)))]]
}
message("Fitting current and paired split-filing models")
current <- current_fit(z[[1]])
earlier <- best_paired_fit(z[[2]])
later <- best_paired_fit(z[[3]])
fixed <- part2_cluster_assign(z[[3]],earlier$centers)$cluster
map_labels <- function(reference,candidate) {
  map <- part2_cluster_align(reference,candidate)$mapping
  setNames(map$aligned_cluster,map$candidate_cluster)
}
apply_map <- function(x, map) unname(map[x])
current_raw <- paste0("C",current$cluster)
current_map <- map_labels(base_current,current_raw)
earlier_map <- map_labels(actual$cluster_2025,earlier$cluster)
later_map <- map_labels(fixed,later$cluster)
after <- list(apply_map(current_raw,current_map), apply_map(earlier$cluster,earlier_map),
              apply_map(fixed,earlier_map),apply_map(apply_map(later$cluster,later_map),earlier_map))
before <- list(base_current, actual$cluster_2025, actual$cluster_2026_fixed, actual$cluster_2026_refit_aligned)
samples <- c("current_2026","paired_2025","paired_2026_fixed","paired_2026_refit")
current_labels <- setNames(current_model$labels$tentative_name,paste0("C",current_model$labels$cluster))
pair_labels <- jsonlite::fromJSON("config/part2_cluster_interpretation.json")$clusters
pair_labels <- setNames(pair_labels$short_label,pair_labels$cluster)
# Use the highest mean actual filing rate to identify a geographic comparator.
# For fixed 2026, carry the 2025 group forward. Check its observed rank below.
top_rate <- function(rate, cluster) names(which.max(tapply(rate,cluster,mean)))
high_rate_id <- vapply(seq_along(samples), function(i)
  top_rate(inputs[[min(i,3L)]]$all_filing_rate,after[[i]]),character(1))
high_rate_id[3] <- high_rate_id[2]
cells <- bind_rows(lapply(seq_along(samples), function(i) {
  df <- inputs[[min(i,3L)]]
  names_by_id <- if (i==1L) current_labels else pair_labels
  eviction_id <- names(names_by_id)[grepl("eviction",names_by_id,ignore.case=TRUE)]
  stopifnot(length(eviction_id)==1L)
  old <- before[[i]] == eviction_id
  new <- after[[i]] == high_rate_id[i]
  data.frame(sample=samples[i],hex_id=df$hex_id,baseline_id=before[[i]],split_id=after[[i]],
    baseline_profile=unname(names_by_id[before[[i]]]),baseline_overlap_label=unname(names_by_id[after[[i]]]),
    old_eviction=old,split_high_rate=new,
    high_rate_change=case_when(old & new ~ "Retained", old ~ "Left", new ~ "Entered", TRUE ~ "Neither"),
    df[c("all_filing_rate",paste0(groups,"_rate"),indices)],check.names=FALSE)
}))
stopifnot(!anyNA(cells), !anyDuplicated(cells[c("sample","hex_id")]))
profiles <- cells |> group_by(sample,split_id,baseline_overlap_label,split_high_rate) |>
  summarise(hexes=n(), across(c(all_filing_rate,ends_with("_rate"), ends_with("_index")),mean),.groups="drop")
summary <- cells |> group_by(sample) |> summarise(eligible=n(),retained=sum(high_rate_change=="Retained"),
  left=sum(high_rate_change=="Left"),entered=sum(high_rate_change=="Entered"), baseline=retained+left,
  split=retained+entered, retention=retained/baseline, jaccard=retained/(baseline+entered),
  mean_rate_old=mean(all_filing_rate[old_eviction]),mean_rate_split=mean(all_filing_rate[split_high_rate]),
  any_profile_changes=sum(baseline_id!=split_id), adjusted_rand=part2_cluster_ari(baseline_id,split_id),.groups="drop")
transitions <- count(cells, sample, baseline_profile, split_id, baseline_overlap_label, name="hexes")
# Unweighted standardized centers expose which variables characterize each group.
centers <- bind_rows(lapply(seq_along(samples), function(i) {
  matrix <- z[[min(i,3L)]]
  matrix[,indices] <- matrix[,indices]/axis_multiplier
  as.data.frame(matrix) |> mutate(split_id=after[[i]]) |> group_by(split_id) |>
    summarise(across(everything(),mean),.groups="drop") |> mutate(sample=samples[i])
}))
movement <- data.frame(old_2025=before[[2]],old_2026=before[[3]],new_2025=after[[2]],new_2026=after[[3]]) |>
  count(moved_all_filings=old_2025!=old_2026,moved_split=new_2025!=new_2026,name="hexes")
write_result(cells,"assignments_by_hex.csv")
write_result(summary,"cluster_comparison.csv")
write_result(transitions,"profile_transitions.csv")
write_result(profiles,"profile_means.csv")
write_result(centers,"profile_standardized_means.csv")
write_result(movement,"paired_movement.csv")
saveRDS(list(filing_groups=groups,eviction_axis_multiplier=axis_multiplier,current_scale=current_scale,
  paired_scale=pair_scale,current_centers=current$centers,baseline_centers=earlier$centers,
  refit_centers=later$centers,current_map=current_map,earlier_map=earlier_map,later_map=later_map),
  file.path(out,"split_cluster_models.rds"))
print(summary,width=Inf)
