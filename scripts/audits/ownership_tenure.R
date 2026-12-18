# Compare the current ownership measures with unstandardized ACS renter share.
# Run from the repository root. Writes only this audit's output directory.
# Native block-group checks aggregate parcel evidence directly, not hex scores.
suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(sf)
  library(readr)
  library(ggplot2)
  library(patchwork)
})

root <- "output/ownership_tenure_audit"
dir.create(root, recursive = TRUE, showWarnings = FALSE)
paths <- c(
  measurement = "output/part1/measurement/current_measurement.rds",
  parcels = "output/residential_parcels_unit_promoted.rds",
  ownership = "output/part2/ownership/parcel_ownership_snapshots.rds",
  acs = "data/raw_acs/acs_2024_acs5_block_group_demographics.rds",
  grid = "output/hex_grid.rds",
  specification = "config/ownership_snapshot_spec.json",
  classifier = "../landlord-mapper/historical_ownership.py",
  script = "scripts/audits/ownership_tenure.R"
)
hashes <- function() vapply(paths, digest::digest, character(1), file = TRUE, algo = "sha256")
before <- hashes()
x <- readRDS(paths[["measurement"]])
stopifnot(!anyDuplicated(x$hex_id), all(x$acs_year == 2024),
  all(x$ownership_tax_year == 2025), all(x$analysis_as_of_date == as.Date("2026-04-01")))
x$raw_acs_renter_share <- ifelse(x$total_tenure > 0,
  100 * x$renter_occupied / x$total_tenure, NA_real_)
stopifnot(isTRUE(all.equal(x$raw_acs_renter_share, x$pct_renter)))
x$log_residential_density <- log1p(x$residential_units / x$area_km2)
x$ownership_audit_eligible <- x$in_current_city_scope %in% TRUE &
  x$ownership_current_usable %in% TRUE & is.finite(x$raw_acs_renter_share)
measures <- c("pct_corporate_units", "corporate_owned_units_per_km2",
  "pct_financialized_owner_parcels", "pct_corporate_parcels", "ownership_pressure_index",
  "pct_private_corporate_units", "pct_private_portfolio_100_units")
samples <- list(primary_cluster_sample = x[x$primary_cluster_eligible %in% TRUE, ],
  current_city_ownership_sample = x[x$ownership_audit_eligible, ])
stopifnot(all(samples$primary_cluster_sample$ownership_audit_eligible))
weighted_cor <- function(a, b, w) {
  ok <- is.finite(a) & is.finite(b) & is.finite(w) & w > 0
  a <- a[ok]; b <- b[ok]; w <- w[ok] / sum(w[ok])
  a <- a - sum(w * a); b <- b - sum(w * b)
  sum(w * a * b) / sqrt(sum(w * a * a) * sum(w * b * b))
}
correlations <- function(d, sample, variables = measures) {
  bind_rows(lapply(variables, function(v) {
    ok <- is.finite(d[[v]]) & is.finite(d$raw_acs_renter_share)
    a <- d[[v]][ok]; b <- d$raw_acs_renter_share[ok]
    r <- cor(a, b)
    data.frame(sample = sample, indicator = v, n = sum(ok), pearson_r = r,
      spearman_rho = cor(a, b, method = "spearman"), linear_r_squared = r^2,
      residential_unit_weighted_r = weighted_cor(a, b, d$residential_units[ok]),
      acs_occupied_unit_weighted_r = weighted_cor(a, b, d$total_tenure[ok]))
  }))
}
hex_correlations <- bind_rows(lapply(names(samples), function(n) correlations(samples[[n]], n)))
write_csv(hex_correlations, file.path(root, "hex_correlations.csv"))
keep <- c("hex_id", "source_county", "analysis_as_of_date", "acs_year", "ownership_tax_year",
  "primary_cluster_eligible", "ownership_audit_eligible", "area_km2", "residential_units",
  "total_tenure", "renter_occupied", "raw_acs_renter_share", "ownership_observed_units",
  "ownership_unit_coverage", "ownership_parcel_coverage", measures, "log_residential_density")
write_csv(x[x$ownership_audit_eligible, keep], file.path(root, "hex_comparison.csv"))
primary <- samples$primary_cluster_sample
matrix_vars <- c("raw_acs_renter_share", measures, "log_residential_density")
cm <- cor(primary[matrix_vars], use = "complete.obs")
write_csv(data.frame(indicator = rownames(cm), cm, check.names = FALSE),
  file.path(root, "indicator_correlation_matrix.csv"))
regressions <- bind_rows(lapply(names(samples), function(n) {
  d <- samples[[n]]
  bind_rows(lapply(measures, function(v) {
    bind_rows(lapply(c("raw_acs_renter_share", "raw_acs_renter_share + log_residential_density"), function(rhs) {
      fit <- lm(reformulate(rhs, response = v), data = d)
      data.frame(sample = n, indicator = v, predictors = rhs, n = nobs(fit),
        r_squared = summary(fit)$r.squared, residual_sd = sd(residuals(fit)))
    }))
  }))
}))
write_csv(regressions, file.path(root, "descriptive_regressions.csv"))
bands <- primary %>% mutate(renter_band = cut(pmin(100, pmax(0, raw_acs_renter_share)),
  breaks = seq(0, 100, 20), include.lowest = TRUE)) %>% group_by(renter_band) %>%
  summarise(n = n(), renter_mean = mean(raw_acs_renter_share),
    corporate_share_p25 = quantile(pct_corporate_units, .25),
    corporate_share_median = median(pct_corporate_units),
    corporate_share_p75 = quantile(pct_corporate_units, .75),
    ownership_index_p25 = quantile(ownership_pressure_index, .25),
    ownership_index_median = median(ownership_pressure_index),
    ownership_index_p75 = quantile(ownership_pressure_index, .75), .groups = "drop")
write_csv(bands, file.path(root, "renter_band_profiles.csv"))

message("Hex comparisons complete; aggregating ownership directly to native ACS block groups.")
p <- readRDS(paths[["ownership"]]) %>%
  filter(tax_year == 2025, !is.na(hex_id)) %>%
  select(parcel_id, hex_id, residential_units, is_corporate_owned, has_financialized_owner)
coords <- readRDS(paths[["parcels"]]) %>% select(parcel_id, lon, lat)
stopifnot(!anyDuplicated(p$parcel_id), !anyDuplicated(coords$parcel_id))
p <- left_join(p, coords, by = "parcel_id")
stopifnot(all(is.finite(p$lon)), all(is.finite(p$lat)))
p$known <- !is.na(p$is_corporate_owned) & !is.na(p$has_financialized_owner)
p$in_city <- x$in_current_city_scope[match(p$hex_id, x$hex_id)] %in% TRUE

# Verify that the exact parcel cohort reproduces the selected current measures.
check <- p %>% group_by(hex_id) %>% summarise(
  units = sum(residential_units), observed_units = sum(residential_units[known]),
  observed_parcels = sum(known),
  corporate_units = sum(residential_units[known & is_corporate_owned %in% TRUE]),
  financialized_parcels = sum(known & has_financialized_owner %in% TRUE), .groups = "drop")
j <- match(primary$hex_id, check$hex_id)
assert_close <- function(a, b) stopifnot(length(a) == length(b),
  all(is.finite(a)), all(is.finite(b)), max(abs(a - b)) < 1e-7)
assert_close(primary$residential_units, check$units[j])
assert_close(primary$pct_corporate_units, 100 * check$corporate_units[j] / check$observed_units[j])
assert_close(primary$pct_financialized_owner_parcels,
  100 * check$financialized_parcels[j] / check$observed_parcels[j])
assert_close(primary$corporate_owned_units_per_km2, check$corporate_units[j] / primary$area_km2)

acs <- readRDS(paths[["acs"]])
bg_geom <- acs[acs$variable == "total_tenure", "GEOID"] %>% st_transform(26914)
stopifnot(!anyDuplicated(bg_geom$GEOID))
raw_bg <- acs %>% st_drop_geometry() %>%
  filter(variable %in% c("total_tenure", "renter_occupied", "total_housing_units")) %>%
  select(GEOID, variable, estimate, moe) %>%
  pivot_wider(names_from = variable, values_from = c(estimate, moe)) %>%
  mutate(total_tenure = estimate_total_tenure,
    raw_acs_renter_share = ifelse(total_tenure > 0, 100 * estimate_renter_occupied / total_tenure, NA_real_))
points <- st_as_sf(p, coords = c("lon", "lat"), crs = 4326) %>% st_transform(26914)
joined <- st_join(points, bg_geom, join = st_within, left = TRUE)
stopifnot(nrow(joined) == nrow(p), !anyNA(joined$GEOID))
bg <- joined %>% st_drop_geometry() %>% group_by(GEOID) %>% summarise(
  residential_parcels = n(),
  city_units = sum(residential_units[in_city]),
  observed_units = sum(residential_units[known]), observed_parcels = sum(known),
  corporate_units = sum(residential_units[known & is_corporate_owned %in% TRUE]),
  corporate_parcels = sum(known & is_corporate_owned %in% TRUE),
  financialized_parcels = sum(known & has_financialized_owner %in% TRUE),
  residential_units = sum(residential_units), .groups = "drop") %>%
  left_join(raw_bg, by = "GEOID") %>% mutate(
    pct_corporate_units = 100 * corporate_units / observed_units,
    pct_corporate_parcels = 100 * corporate_parcels / observed_parcels,
    pct_financialized_owner_parcels = 100 * financialized_parcels / observed_parcels,
    ownership_unit_coverage = observed_units / residential_units,
    ownership_parcel_coverage = observed_parcels / residential_parcels,
    city_unit_share = city_units / residential_units)

# Do not compare a partial project fragment with ACS estimates for an entire BG.
grid <- readRDS(paths[["grid"]]) %>% st_transform(26914)
footprint <- st_union(st_geometry(grid))
bg_supported <- bg_geom[bg_geom$GEOID %in% bg$GEOID, ]
bg_supported$bg_area_m2 <- as.numeric(st_area(bg_supported))
inside <- suppressWarnings(st_intersection(bg_supported, footprint))
area <- inside %>% mutate(inside_area_m2 = as.numeric(st_area(geometry))) %>%
  st_drop_geometry() %>% group_by(GEOID) %>%
  summarise(grid_area_coverage = sum(inside_area_m2) / first(bg_area_m2), .groups = "drop")
bg <- bg %>% left_join(area, by = "GEOID") %>%
  mutate(native_eligible = grid_area_coverage >= .99 & city_unit_share >= .95 &
    observed_units >= 20 & ownership_unit_coverage >= .95 & ownership_parcel_coverage >= .95 &
    total_tenure >= 20 & is.finite(raw_acs_renter_share))
bg$native_eligible[is.na(bg$native_eligible)] <- FALSE
native <- bg[bg$native_eligible, ]
stopifnot(nrow(native) > 20)
native_correlations <- correlations(native, "native_block_groups",
  c("pct_corporate_units", "pct_financialized_owner_parcels", "pct_corporate_parcels"))
native100 <- bg %>% filter(native_eligible, total_tenure >= 100)
native_correlations <- bind_rows(native_correlations, correlations(native100,
  "native_block_groups_100_occupied_min", c("pct_corporate_units", "pct_financialized_owner_parcels")))
# Sensitivity to discrepant ACS/current-inventory unit totals, and to the
# geographic selection used by the native-BG comparison.
native_consistent_units <- native %>% filter(
  residential_units / estimate_total_housing_units >= .75,
  residential_units / estimate_total_housing_units <= 1.25)
native_correlations <- bind_rows(native_correlations, correlations(native_consistent_units,
  "native_block_groups_inventory_within_25pct_acs",
  c("pct_corporate_units", "pct_financialized_owner_parcels")))
hex_native_coverage <- joined %>% st_drop_geometry() %>% group_by(hex_id) %>%
  summarise(native_eligible_unit_share = sum(residential_units[GEOID %in% native$GEOID]) /
    sum(residential_units), .groups = "drop")
matched_hexes <- primary %>% inner_join(hex_native_coverage, by = "hex_id") %>%
  filter(native_eligible_unit_share >= .95)
hex_correlations <- bind_rows(hex_correlations, correlations(matched_hexes,
  "primary_hexes_95pct_units_in_native_bg_sample"))
write_csv(hex_correlations, file.path(root, "hex_correlations.csv"))
write_csv(native_correlations, file.path(root, "native_block_group_correlations.csv"))
write_csv(bg, file.path(root, "native_block_group_comparison.csv"))

scatter <- function(d, y, title, ylab, colour, identity_line = FALSE) {
  r <- cor(d$raw_acs_renter_share, d[[y]])
  plot <- ggplot(d, aes(x = raw_acs_renter_share, y = .data[[y]]))
  if (identity_line) plot <- plot + geom_abline(slope = 1, intercept = 0,
    colour = "#A5A9AF", linetype = "dashed", linewidth = .4)
  plot + geom_point(colour = colour, alpha = if (nrow(d) > 1000) .20 else .45, size = 1.3) +
    geom_smooth(method = "lm", formula = y ~ x, se = FALSE, colour = "#1A2633", linewidth = .7) +
    coord_cartesian(xlim = c(0, 100), ylim = c(0, 100)) +
    scale_x_continuous(breaks = seq(0, 100, 25)) +
    scale_y_continuous(breaks = seq(0, 100, 25)) +
    labs(title = title, subtitle = sprintf("Pearson r = %.2f | n = %s", r, format(nrow(d), big.mark = ",")),
      x = "ACS renter share of occupied housing (%)", y = ylab) +
    theme_minimal(base_size = 12) + theme(panel.grid.minor = element_blank(),
      plot.title = element_text(face = "bold", size = 13),
      plot.subtitle = element_text(colour = "#525E6B"), plot.margin = margin(10, 12, 10, 10))
}
fig <- (scatter(primary, "pct_corporate_units", "Corporate unit share: EWS hexes",
    "Corporate share of observed units (%)", "#226D91", TRUE) +
  scatter(native, "pct_corporate_units", "Corporate unit share: native block groups",
    "Corporate share of observed units (%)", "#BD6535", TRUE)) /
  (scatter(primary, "pct_financialized_owner_parcels", "Entity-name parcel share: EWS hexes",
    "Financialized-name parcel share (%)", "#226D91") +
  scatter(primary, "ownership_pressure_index", "Private portfolios of 50+ homes in EWS hexes",
    "Share of observed homes (%)", "#226D91")) +
  plot_annotation(title = "Ownership signals overlap with tenure; the overlap depends on geography",
    subtitle = "2025 appraisal ownership and 2020-2024 ACS | April 2026 EWS snapshot",
    caption = paste("Hexes: current cluster-eligible sample. Block groups: direct parcel aggregation, at least 99% grid-area coverage,",
      "95% city-unit share and 95% known ownership coverage. Lines are descriptive fits; dashed lines show equality.",
      "Different dates, occupancy denominators, allocation and classification error can also create differences.", sep = "\n"),
    theme = theme(plot.title = element_text(face = "bold", size = 17),
      plot.subtitle = element_text(size = 12), plot.caption = element_text(hjust = 0, size = 9)))
ggsave(file.path(root, "ownership_vs_acs_tenure.png"), fig, width = 12, height = 10, dpi = 180, bg = "white")
ggsave(file.path(root, "ownership_vs_acs_tenure.pdf"), fig, width = 12, height = 10, bg = "white")
stopifnot(identical(before, hashes()))
manifest <- list(audit_date = "2026-11-20", analysis_cutoff = "2026-04-01", acs_vintage = 2024,
  ownership_tax_year = 2025, inputs = data.frame(path = paths, sha256 = before),
  cluster_hexes = nrow(primary), ownership_hexes = nrow(samples$current_city_ownership_sample),
  native_block_groups = nrow(native),
  matched_footprint_hexes = nrow(matched_hexes),
  native_block_groups_with_comparable_unit_totals = nrow(native_consistent_units),
  raw_tenure_definition = "100 * ACS B25003_003E / B25003_001E; no index scaling",
  native_geography_screen = "At least 99% BG area in canonical grid and 95% EWS units in current city scope",
  native_evidence_screen = "At least 20 known units; 95% known units and parcels; at least 20 ACS occupied units",
  validation = c("Raw ACS ratio equals production pct_renter", "Parcel aggregation reproduces all three corporate ownership diagnostics",
    "Unique parcel/BG joins", "All input checksums unchanged"),
  interpretation = "Descriptive correlations only; no causal or displacement-prediction validation",
  session_info = capture.output(sessionInfo()))
jsonlite::write_json(manifest, file.path(root, "audit_manifest.json"), pretty = TRUE, auto_unbox = TRUE)
print(hex_correlations)
print(native_correlations)
print(bands)
