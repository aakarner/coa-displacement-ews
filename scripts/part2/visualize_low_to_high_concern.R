# Highlight the two specified concern transitions in the frozen Part 2 comparison.
# Rendering only: no fitting, assignment changes, or manuscript updates.
suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
  library(sf)
})
source("R/grid_contract.R")

inputs <- c("output/hex_grid.rds", "output/hex_grid_manifest.json",
  "output/part2/interpretation/part2_concern_assignments.rds",
  "output/part2/clusters/part2_cluster_assignments.rds",
  "output/part2/interpretation/part2_concern_transitions.csv",
  "config/part2_cluster_interpretation.json")
hashes <- vapply(inputs, digest::digest, character(1), file = TRUE, algo = "sha256")
contract <- grid_contract()
assignments <- readRDS(inputs[3])
clusters <- readRDS(inputs[4])
interpretation <- jsonlite::fromJSON(inputs[6])$clusters
stopifnot(!anyDuplicated(assignments$hex_id),
  setequal(assignments$hex_id, clusters$hex_id))
clusters <- clusters[match(assignments$hex_id, clusters$hex_id), ]
stopifnot(identical(assignments$common_comparison_ready, clusters$common_comparison_ready))
for (period in c("2025", "2026_fixed")) {
  key <- paste0("cluster_", period)
  stopifnot(identical(assignments[[key]], clusters[[key]]),
    identical(assignments[[paste0("concern_", period)]],
      interpretation$concern[match(clusters[[key]], interpretation$cluster)]))
}

selected <- assignments %>%
  filter(common_comparison_ready, concern_2025 == "Low",
    concern_2026_fixed %in% c("High", "Very high")) %>%
  mutate(transition = if_else(concern_2026_fixed == "High", "Low to High", "Low to Very high"))
stopifnot(!anyDuplicated(selected$hex_id), all(selected$in_current_city_scope))
counts <- table(factor(selected$transition, levels = c("Low to High", "Low to Very high")))
published <- read.csv(inputs[5]) %>%
  filter(concern_2025 == "Low", concern_2026_fixed %in% c("High", "Very high"))
stopifnot(all(as.integer(counts) == published$hexes[match(c("High", "Very high"), published$concern_2026_fixed)]))

grid <- readRDS(inputs[1]) %>% select(hex_id) %>% st_transform(3083)
background <- grid %>% semi_join(filter(assignments, in_current_city_scope), by = "hex_id")
highlight <- grid %>% inner_join(selected, by = "hex_id") %>%
  mutate(transition = factor(transition, levels = names(counts)))
stopifnot(nrow(grid) == contract$grid_cells,
  nrow(background) == contract$city_center_cells, nrow(highlight) == sum(counts))
palette <- c("Low to High" = "#E69F00", "Low to Very high" = "#6A3D9A")
outlines <- c("Low to High" = "#8D6200", "Low to Very high" = "#241238")
widths <- c("Low to High" = 0.15, "Low to Very high" = 0.40)
labels <- paste0(names(counts), " (", as.integer(counts), " cells)")

p <- ggplot() +
  geom_sf(data = background, fill = "#E9ECEF", color = NA) +
  geom_sf(data = highlight,
    aes(fill = transition, color = transition, linewidth = transition)) +
  scale_fill_manual(values = palette, labels = labels, name = NULL, drop = FALSE) +
  scale_color_manual(values = outlines, labels = labels, name = NULL, drop = FALSE) +
  scale_linewidth_manual(values = widths, labels = labels, name = NULL, drop = FALSE) +
  coord_sf(datum = NA, expand = FALSE) +
  labs(title = "Cells moving from low to high or very high concern",
    subtitle = "Austin, April 2025–April 2026 · Fixed 2025 cluster definitions",
    caption = paste0("Gray: all other cells in the Austin analysis footprint, including cells outside the paired sample.\n",
      format(sum(assignments$common_comparison_ready), big.mark = ","),
      " paired eligible cells. Concern categories describe cluster profiles, not confirmed displacement.")) +
  theme_void(base_family = "sans", base_size = 14) +
  theme(plot.background = element_rect(fill = "white", color = NA),
    plot.title = element_text(face = "bold", size = 21, margin = margin(b = 9)),
    plot.subtitle = element_text(size = 14, color = "#454C53", margin = margin(b = 15)),
    plot.caption = element_text(size = 11, hjust = 0, color = "#454C53", lineheight = 1.2,
      margin = margin(t = 14)),
    plot.title.position = "plot", plot.caption.position = "plot",
    legend.position = "right", legend.text = element_text(size = 14),
    legend.key.height = grid::unit(9, "mm"), legend.key.width = grid::unit(9, "mm"),
    plot.margin = margin(20, 20, 16, 20))

stem <- "figures/part2/part2_low_to_high_concern_map"
ggsave(paste0(stem, ".png"), p, width = 12, height = 10, dpi = 300, bg = "white")
ggsave(paste0(stem, ".svg"), p, width = 12, height = 10, device = svglite::svglite, bg = "white")
readr::write_csv(st_drop_geometry(highlight) %>%
  select(hex_id, cluster_2025, cluster_2026_fixed, concern_2025, concern_2026_fixed, transition),
  paste0(stem, "_cells.csv"))
stopifnot(identical(hashes, vapply(inputs, digest::digest, character(1), file = TRUE, algo = "sha256")))
jsonlite::write_json(list(generated_at_utc = format(Sys.time(), tz = "UTC", usetz = TRUE),
  fixed_2025_definitions = TRUE, paired_cells = sum(assignments$common_comparison_ready),
  counts = as.list(counts), sources = as.list(hashes),
  geometry = "Whole H3 cells; EPSG:3083", inputs_unchanged = TRUE),
  paste0(stem, "_manifest.json"), pretty = TRUE, auto_unbox = TRUE)
print(counts)
