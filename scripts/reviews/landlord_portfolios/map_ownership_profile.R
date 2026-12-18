# Map membership in the ownership profile under alternate definitions and over time.
suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
  library(sf)
})
root <- "output/landlord_portfolio_review"
cells <- read.csv(file.path(root, "ownership_default_by_hex.csv"))
old <- read.csv(file.path(root, "three_component_reference.csv"))
current_labels <- read.csv("config/amenity_cluster_labels.csv")
paired_labels <- read.csv("output/part2/interpretation/part2_cluster_interpretation.csv")
current_id <- paste0("C", current_labels$cluster[which(current_labels$profile_anchor == "ownership_pressure_index")])
paired_id <- paired_labels$cluster[paired_labels$short_label == "Large private portfolios"]
stopifnot(length(current_id) == 1L, length(paired_id) == 1L,
          !anyDuplicated(cells[c("sample", "hex_id")]), !anyDuplicated(old[c("sample", "hex_id")]))
current <- filter(cells, sample == "current_2026") %>%
  left_join(select(old, sample, hex_id, prior_profile), by = c("sample","hex_id"), relationship = "one-to-one")
paired <- filter(cells, sample == "paired_2025") %>%
  select(hex_id, early = default_cluster) %>%
  inner_join(filter(cells, sample == "paired_2026_fixed") %>% select(hex_id, late = default_cluster),
             by = "hex_id", relationship = "one-to-one")
stopifnot(!anyNA(current$prior_profile), sum(cells$sample == "paired_2025") == nrow(paired),
          sum(cells$sample == "paired_2026_fixed") == nrow(paired))

comparison <- bind_rows(
  transmute(current, hex_id, analysis = "Previous default to private 50+", before = prior_profile ==
              "Corporate Ownership + Vulnerability", after = default_cluster == current_id),
  transmute(current, hex_id, analysis = "Corporate share to private 50+", before = corporate_cluster == current_id,
            after = default_cluster == current_id),
  transmute(paired, hex_id, analysis = "Private 50+, April 2025 to April 2026", before = early == paired_id,
            after = late == paired_id)
) %>% mutate(membership = case_when(before & after ~ "In both", after ~ "Entered", before ~ "Left",
                                    TRUE ~ "Other eligible hexes"))
stopifnot(!anyNA(comparison))

hex <- readRDS("output/hex_grid.rds")
areas <- st_read("data/neighborhood_reporting_areas.geojson", quiet = TRUE) %>% st_make_valid()
centers <- st_as_sf(st_drop_geometry(hex), coords = c("longitude", "latitude"), crs = 4326)
hits <- st_within(centers, areas)
stopifnot(all(lengths(hits) <= 1))
area_id <- vapply(hits, function(ix) if (length(ix)) ix else NA_integer_, integer(1))
neighborhoods <- tibble(hex_id = hex$hex_id,
                        neighborhood = coalesce(trimws(areas$neighname[area_id]), "Outside reporting areas"))
by_area <- comparison %>% left_join(neighborhoods, by = "hex_id", relationship = "many-to-one") %>%
  group_by(analysis, neighborhood) %>% summarise(eligible_hexes = n(),
    in_both = sum(before & after), entered = sum(!before & after), left = sum(before & !after),
    before = sum(before), after = sum(after),
    net_change = after - before, .groups = "drop") %>% arrange(analysis, desc(after), neighborhood)
stopifnot(all(by_area$before == by_area$in_both + by_area$left),
          all(by_area$after == by_area$in_both + by_area$entered), !anyNA(by_area))
official <- read.csv("output/part1/neighborhood_cluster_composition.csv") %>%
  filter(cluster == as.integer(sub("C", "", current_id)), hex_count > 0)
actual <- by_area %>% filter(analysis == "Previous default to private 50+", after > 0)
stopifnot(setequal(actual$neighborhood, official$neighborhood_name),
          all(actual$after == official$hex_count[match(actual$neighborhood, official$neighborhood_name)]))
write.csv(by_area, file.path(root, "ownership_profile_by_neighborhood.csv"), row.names = FALSE)

# All panels share a north-up extent. Labels point to representative locations in City reporting areas.
panels <- unique(comparison$analysis)
counts <- comparison %>% group_by(analysis) %>% summarise(before = sum(before), after = sum(after),
  gained = sum(membership == "Entered"), lost = sum(membership == "Left"), .groups = "drop")
counts <- counts[match(panels, counts$analysis), ]
headings <- c("Previous default to 50+ units", "Corporate share to 50+ units", "April 2025 to April 2026")
subheads <- sprintf("%s to %s hexes   ·   %s entered, %s left", counts$before, counts$after, counts$gained, counts$lost)
names(headings) <- panels
names(subheads) <- panels
site_labels <- tibble::tribble(
  ~panel, ~neighborhood, ~label, ~label_lon, ~label_lat,
  1, "AVERY RANCH--LAKELINE", "Avery Ranch–Lakeline", -97.918, 30.503,
  1, "JOLLYVILLE", "Jollyville", -97.921, 30.419,
  1, "SOUTH LAMAR", "South Lamar", -97.918, 30.270,
  2, "TECH RIDGE", "Tech Ridge", -97.662, 30.461,
  2, "NORTH BURNET", "North Burnet", -97.903, 30.367,
  2, "EAST OAK HILL", "East Oak Hill", -97.931, 30.217,
  3, "GRACY WOODS", "Gracy Woods", -97.701, 30.460,
  3, "WINDSOR PARK", "Windsor Park", -97.667, 30.340,
  3, "RIVERSIDE", "Riverside", -97.678, 30.220,
  3, "SLAUGHTER CREEK", "Slaughter Creek", -97.914, 30.128
)
anchors <- st_point_on_surface(st_transform(areas, 26914)) %>% st_transform(4326)
xy <- st_coordinates(anchors)[match(site_labels$neighborhood, trimws(areas$neighname)), , drop = FALSE]
site_labels$x <- xy[, 1]
site_labels$y <- xy[, 2]
stopifnot(!anyNA(site_labels))

mapped <- hex %>% select(hex_id) %>% inner_join(comparison, by = "hex_id", relationship = "one-to-many")
stopifnot(nrow(mapped) == nrow(comparison))
city <- st_read("data/BOUNDARIES_jurisdictions_20260429.geojson", quiet = TRUE) %>%
  filter(jurisdiction_label == "AUSTIN FULL PURPOSE") %>% st_transform(26914) %>%
  st_make_valid() %>% st_union() %>% st_simplify(dTolerance = 65)
reference <- readRDS("output/map_orientation_reference.rds")
roads <- filter(reference$roads, feature_id %in% c("i35", "mopac", "us183"))
palette <- c("In both" = "#626C82", "Entered" = "#007D72", "Left" = "#CF5828", "Other eligible hexes" = "#E0DFDC")
make_panel <- function(i) {
  name <- panels[i]
  m <- filter(mapped, analysis == name)
  words <- filter(site_labels, panel == i)
  ggplot() +
    geom_sf(data = city, fill = "#F6F5F0", color = "#CAC9BF", linewidth = 0.14) +
    geom_sf(data = reference$water, color = "#B1CBD3", linewidth = .42) +
    geom_sf(data = filter(m, membership == "Other eligible hexes"), aes(fill = membership), color = NA) +
    geom_sf(data = roads, color = "#B6B6B3", linewidth = .21) +
    geom_sf(data = filter(m, membership == "In both"), aes(fill = membership), color = NA) +
    geom_sf(data = filter(m, membership %in% c("Left","Entered")), aes(fill = membership),
            color = "#363A39", linewidth = .095) +
    geom_segment(data = words, aes(x = x, y = y, xend = label_lon + .007, yend = label_lat),
                 color = "#565B59", linewidth = .25) +
    geom_label(data = words, aes(x = label_lon, y = label_lat, label = label), hjust = 0,
               label.padding = grid::unit(.10, "lines"), linewidth = 0,
               fill = "#FFFFFFE8", color = "#283936", size = 3.05) +
    scale_fill_manual(values = palette, breaks = names(palette), limits = names(palette), drop = FALSE, name = NULL) +
    guides(fill = guide_legend(override.aes = list(color = NA))) +
    coord_sf(crs = st_crs(4326), default_crs = st_crs(4326), xlim = c(-97.938, -97.545),
             ylim = c(30.098, 30.514), expand = FALSE, datum = NA) +
    labs(title = headings[[name]], subtitle = subheads[[name]]) +
    theme_void(base_size = 12) +
    theme(plot.title = element_text(face = "bold", size = 14, color = "#203632"),
          plot.subtitle = element_text(size = 10.8, color = "#455650", margin = margin(3, 0, 9, 0)),
          plot.margin = margin(5, 6, 3, 6), legend.text = element_text(size = 11.3))
}
p <- patchwork::wrap_plots(lapply(seq_along(panels), make_panel), nrow = 1, guides = "collect") +
  patchwork::plot_annotation(title = "Where Austin’s large private portfolio profile appears",
    subtitle = "The first two maps compare definitions in April 2026. The third follows the 50-unit profile on the same hexes over one year.",
    caption = paste("Current comparisons cover 2,694 eligible hexes. The paired comparison covers 2,515 and uses the April 2025 cluster centers at both dates.",
                    "Light boundary shows Austin’s full-purpose jurisdiction. Neighborhood labels use City reporting areas.", sep = "\n"),
    theme = theme(plot.title = element_text(face = "bold", size = 23, color = "#173A33"),
                  plot.subtitle = element_text(size = 13, color = "#3A4945", margin = margin(5,0,12,0)),
                  plot.caption = element_text(hjust = 0, size = 10.1, color = "#495852", lineheight = 1.2),
                  plot.margin = margin(14,15,12,15))) &
  theme(legend.position = "bottom")
ggsave(file.path(root, "ownership_profile_geography.png"), p, width = 15, height = 8.8, dpi = 190, bg = "white")
