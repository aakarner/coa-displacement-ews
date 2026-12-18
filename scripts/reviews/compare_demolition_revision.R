# Compare the frozen pre-revision products to the rebuilt current and paired
# models. Match on hex ID and substantive profile, since k-means IDs can change.
suppressPackageStartupMessages({library(dplyr); library(readr)})
source("R/part2_clusters.R")
root <- "output/part1/demolition_revision"
before <- file.path(root, "before")
read_table <- function(path) read_csv(path, show_col_types = FALSE)
exports <- function(x, name) write_csv(x, file.path(root, name))

current <- function(measurement, assignments) {
  m <- readRDS(measurement)
  a <- read_table(assignments)
  m <- m[m$primary_cluster_eligible, ]
  stopifnot(!anyDuplicated(a$hex_id), !anyDuplicated(m$hex_id), setequal(m$hex_id, a$hex_id))
  a <- a[match(m$hex_id, a$hex_id), ]
  stopifnot(isTRUE(all.equal(m$demolition_pressure_index, a$demolition_pressure_index)))
  result <- tibble(hex_id = m$hex_id, h3_index = a$h3_index,
    previous = m$demo_previous_24mo, recent = m$demo_latest_24mo,
    total_recent = m$demo_total_latest_24mo, score = m$demolition_pressure_index,
    profile = a$tentative_name, tier = a$concern_level)
  list(cells = result, measures = m)
}
old <- current(file.path(before, "current_measurement.rds"), file.path(before, "baseline_cluster_assignments.csv"))
permit_baseline <- function(path) file.path("output/demolition_unit_sensitivity/permit_baseline", path)
new <- current(permit_baseline("output/part1/measurement/current_measurement.rds"),
  permit_baseline("output/part1/baseline_cluster_assignments.csv"))
other <- setdiff(readRDS(file.path(before, "baseline_cluster_model.rds"))$features, "demolition_pressure_index")
stopifnot(identical(old$cells$hex_id, new$cells$hex_id),
          all(vapply(other, function(f) identical(old$measures[[f]], new$measures[[f]]), logical(1))))
cells <- inner_join(old$cells, new$cells, by = c("hex_id", "h3_index"), suffix = c("_before", "_revised")) |>
  mutate(score_change = score_revised - score_before, recent_change = recent_revised - recent_before,
         changed_profile = profile_before != profile_revised, changed_tier = tier_before != tier_revised)
exports(cells, "current_hex_comparison.csv")
exports(count(cells, profile_before, profile_revised, sort = TRUE), "current_profile_transitions.csv")
stats <- function(a, b) {
  tibble(n = length(a), mean_before = mean(a), mean_revised = mean(b),
    pearson = cor(a, b), spearman = cor(a, b, method = "spearman"),
    mean_absolute_difference = mean(abs(b - a)), unchanged = sum(abs(b - a) < 1e-8),
    increased = sum(b - a >= 1e-8), decreased = sum(b - a <= -1e-8))
}
exports(stats(cells$score_before, cells$score_revised), "current_indicator_comparison.csv")

# Reconcile source additions and exclusions before applying geography or eligibility.
ledger <- read_table("output/part2/demolitions/demolition_source_row_audit.csv") |>
  filter(between(issue_date, as.Date("2024-04-02"), as.Date("2026-04-01")))
stopifnot(!anyDuplicated(ledger$permit_id), !anyNA(ledger$permit_id))
changes <- ledger |> filter(legacy_selected != selected_residential_demolition) |>
  count(selected_residential_demolition, selection_reason, name = "permits")
exports(changes, "current_source_changes.csv")
raw <- read_csv("data/Issued_Construction_Permits_20260401.csv",
  col_select = c("Permit Num", "Permit Class", "Project ID", "Master Permit Num", "Description"),
  col_types = cols(.default = col_character()), progress = FALSE) |>
  mutate(source_row_id = row_number())
changed_permits <- ledger |> filter(legacy_selected != selected_residential_demolition) |>
  inner_join(raw, by = "source_row_id", relationship = "one-to-one")
stopifnot(all(changed_permits$permit_id == changed_permits$`Permit Num`))
exports(changed_permits, "current_changed_permits.csv")

paired_assignments <- function(path, mapping) {
  x <- read_table(path) |> filter(common_comparison_ready)
  groups <- jsonlite::fromJSON(mapping)$clusters
  profile <- setNames(groups$short_label, groups$cluster)
  tier <- setNames(groups$concern_rank, groups$cluster)
  stopifnot(!anyDuplicated(x$hex_id), all(x$cluster_2025 %in% groups$cluster),
            all(x$cluster_2026_fixed %in% groups$cluster))
  tibble(hex_id = x$hex_id, profile_2025 = unname(profile[x$cluster_2025]),
    profile_2026 = unname(profile[x$cluster_2026_fixed]),
    tier_2025 = unname(tier[x$cluster_2025]), tier_2026 = unname(tier[x$cluster_2026_fixed]),
    moved = x$moved_fixed)
}
pa <- paired_assignments(file.path(before, "part2_cluster_assignments.csv"), file.path(before, "part2_cluster_interpretation.json"))
pb <- paired_assignments(permit_baseline("output/part2/clusters/part2_cluster_assignments.csv"),
  permit_baseline("config/part2_cluster_interpretation.json"))
stopifnot(setequal(pa$hex_id, pb$hex_id))
paired <- inner_join(pa, pb, by = "hex_id", suffix = c("_before", "_revised"))
exports(paired, "paired_hex_comparison.csv")
profile_stats <- function(a,b) tibble(n = length(a), same = sum(a == b),
  switched = sum(a != b), percent_switched = 100 * mean(a != b), adjusted_rand = part2_cluster_ari(a,b))
comparison <- bind_rows(
  current_2026 = profile_stats(cells$profile_before, cells$profile_revised),
  paired_2025 = profile_stats(paired$profile_2025_before, paired$profile_2025_revised),
  paired_fixed_2026 = profile_stats(paired$profile_2026_before, paired$profile_2026_revised),
  .id = "comparison")
exports(comparison, "cluster_agreement.csv")
print(comparison)
print(stats(cells$score_before, cells$score_revised))
print(changes)
print(count(paired, moved_before, moved_revised))


# A single map distinguishes local turnover from a small net change in size.
demo_profile <- "Demolition-Permit Concentration"
grid <- readRDS("output/hex_grid.rds") |> sf::st_transform(3083) |>
  inner_join(select(cells, hex_id, profile_before, profile_revised), by = "hex_id") |>
  mutate(membership = case_when(
    profile_before == demo_profile & profile_revised == demo_profile ~ "In both",
    profile_before == demo_profile ~ "Left",
    profile_revised == demo_profile ~ "Entered",
    TRUE ~ "Other eligible hexes"))
stopifnot(nrow(grid) == nrow(cells))
turnover <- sf::st_drop_geometry(grid) |> filter(membership %in% c("Entered", "Left")) |>
  inner_join(select(cells, hex_id, recent_change), by = "hex_id") |>
  count(membership, count_direction = sign(recent_change), name = "hexes")
exports(turnover, "demolition_profile_turnover.csv")
colors <- c("In both" = "#4C5358", "Left" = "#C44E18", "Entered" = "#06758A",
            "Other eligible hexes" = "#E3E6E6")
sizes <- table(grid$membership)
legend <- sprintf("%s (%s)", names(colors), format(sizes[names(colors)], big.mark = ",", trim = TRUE))
map <- ggplot2::ggplot(grid) +
  ggplot2::geom_sf(ggplot2::aes(fill = membership), color = NA) +
  ggplot2::scale_fill_manual(values = colors, breaks = names(colors), labels = legend, name = NULL) +
  ggplot2::coord_sf(datum = NA) +
  ggplot2::labs(title = "Where the demolition cluster changed",
    subtitle = "Austin early warning system, April 2026") +
  ggplot2::theme_void(base_size = 12) +
  ggplot2::theme(plot.title = ggplot2::element_text(face = "bold"),
    legend.position = "bottom", plot.margin = ggplot2::margin(16, 16, 12, 16)) +
  ggplot2::guides(fill = ggplot2::guide_legend(nrow = 2, byrow = TRUE))
ggplot2::ggsave(file.path(root, "demolition_cluster_change.png"), map,
  width = 7, height = 7.6, dpi = 180, bg = "white")
