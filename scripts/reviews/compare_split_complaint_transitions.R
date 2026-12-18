# Compare archived aggregate-311 Part 2 assignments with the split baseline.
suppressPackageStartupMessages({library(dplyr); library(readr)})
prior <- "output/part1/split_311/prior_seven"
current <- "output/part2/interpretation"
out <- "output/part2/split_complaint_comparison"
dir.create(out, recursive = TRUE, showWarnings = FALSE)
load_cells <- function(root) {
  read_csv(file.path(root, "part2_concern_assignments.csv"), show_col_types = FALSE) |>
    filter(common_comparison_ready) |>
    select(hex_id, cluster_2025, cluster_2026_fixed, concern_2025, concern_2026_fixed,
           concern_direction, moved_fixed)
}
old <- load_cells(prior)
new <- load_cells(current)
stopifnot(!anyDuplicated(old$hex_id), !anyDuplicated(new$hex_id), setequal(old$hex_id, new$hex_id))
labels <- jsonlite::fromJSON("config/part2_cluster_interpretation.json")$clusters
profiles <- setNames(labels$short_label, labels$cluster)
new <- mutate(new, from_profile = unname(profiles[cluster_2025]), to_profile = unname(profiles[cluster_2026_fixed]))
cells <- inner_join(old, new, by = "hex_id", suffix = c("_seven", "_eight"), relationship = "one-to-one")
write_csv(cells, file.path(out, "seven_vs_eight_by_hex.csv"))
write_csv(count(cells, moved_fixed_seven, moved_fixed_eight, name = "hexes"),
          file.path(out, "movement_agreement.csv"))
write_csv(count(cells, concern_direction_seven, concern_direction_eight, name = "hexes"),
          file.path(out, "concern_direction_agreement.csv"))
flows <- count(new, from_profile, to_profile, name = "hexes") |>
  tidyr::complete(from_profile = unname(profiles), to_profile = unname(profiles), fill = list(hexes = 0L)) |>
  group_by(from_profile) |> mutate(share_of_2025_profile = hexes / sum(hexes)) |> ungroup()
stopifnot(sum(flows$hexes) == nrow(new), nrow(flows) == nrow(labels)^2)
write_csv(flows, file.path(out, "named_transitions.csv"))

# Count the same folder openings that feed the model and retain the origin audit.
folders <- readRDS("output/code_folders/events.rds")
eligible_folders <- filter(folders, inside_city, hex_id %in% new$hex_id,
                          category %in% c("structure_condition", "property_abatement"))
counts <- lapply(c("2025-04-01", "2026-04-01"), function(cutoff) {
  start <- as.Date(sprintf("%d-04-02", as.integer(substr(cutoff, 1, 4)) - 1))
  window <- filter(eligible_folders, opened >= start, opened <= as.Date(cutoff))
  window |> group_by(category) |>
    summarise(analysis_as_of_date = cutoff, folders = n(), no_request_number = sum(request_link == "blank"),
              investigator_reported = sum(investigator_reported %in% TRUE),
              program_without_number = sum(program_related %in% TRUE & request_link == "blank"),
              program_unknown = sum(is.na(program_related)),
              program_related = sum(program_related %in% TRUE), .groups = "drop")
})
counts <- bind_rows(counts)
scores <- readRDS("output/part2/matrix/complaint_counts.rds")
for (i in seq_len(nrow(counts))) {
  rows <- scores$hex_id %in% new$hex_id & scores$analysis_as_of_date == as.Date(counts$analysis_as_of_date[i])
  stopifnot(counts$folders[i] == sum(scores[[paste0(counts$category[i], "_recent")]][rows]))
}
write_csv(counts, file.path(out, "complaints_by_reporter_and_program.csv"))

linked <- load_cells("output/part1/split_311/prior_linked_eight")
stopifnot(setequal(linked$hex_id, new$hex_id))
comparison <- inner_join(linked, new, by = "hex_id", suffix = c("_linked", "_all"), relationship = "one-to-one")
write_csv(comparison, file.path(out, "linked_vs_all_folders_by_hex.csv"))
