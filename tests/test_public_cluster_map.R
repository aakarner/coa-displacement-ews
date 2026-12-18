# Check the shipped Leaflet payload against each grid polygon and fitted cell.
suppressPackageStartupMessages({library(sf); library(xml2)})
source("R/grid_contract.R")
args <- commandArgs(trailingOnly = TRUE)
page <- if (length(args)) args[[1]] else "site/index.html"
node <- xml_find_first(read_html(page, options = c("RECOVER", "HUGE", "NONET")),
  "//script[@type='application/json' and @data-for]")
widget <- jsonlite::fromJSON(xml_text(node), simplifyVector = FALSE)
calls <- widget$x$calls
layers <- Filter(function(call) {
  call$method == "addPolygons" && grepl("^(No cluster:|Cluster )", call$args[[3]])
}, calls)
grid <- st_transform(readRDS("output/hex_grid.rds"), 4326)
measure <- readRDS("output/part1/measurement/current_measurement.rds")
assigned <- read.csv("output/part1/baseline_cluster_assignments.csv")
names_by_id <- setNames(paste0("Cluster ", assigned$display_cluster, ": ", assigned$tentative_name), assigned$hex_id)
stopifnot(grid_contract()$grid_cells == nrow(grid), length(unique(names_by_id)) == 8L)
seen <- integer()
for (layer in layers) {
  polygons <- layer$args[[1]]
  group <- layer$args[[3]]
  popups <- unlist(layer$args[[5]], use.names = FALSE)
  stopifnot(length(polygons) == length(popups), all(grepl("Hex ID:</strong> [0-9]+", popups)))
  ids <- as.integer(sub(".*Hex ID:</strong> ([0-9]+).*", "\\1", popups))
  seen <- c(seen, ids)
  ix <- match(ids, grid$hex_id)
  stopifnot(!anyNA(ix))
  for (j in seq_along(ids)) {
    ring <- polygons[[j]][[1]][[1]]
    vertices <- st_coordinates(st_geometry(grid)[[ix[j]]])
    sort_points <- function(x, y) cbind(x, y)[order(x, y), , drop = FALSE]
    actual <- sort_points(unlist(ring$lng), unlist(ring$lat))
    expected <- sort_points(vertices[, "X"], vertices[, "Y"])
    stopifnot(isTRUE(all.equal(unname(actual), unname(expected), tolerance = 1e-9)))
  }
  if (startsWith(group, "Cluster ")) {
    stopifnot(all(names_by_id[as.character(ids)] == group))
    rows <- match(ids, measure$hex_id)
    demo <- measure$demo_latest_24mo[rows]
    homes <- round(measure$demo_units_latest_24mo[rows],1)
    checks <- list(
      paste0("Latest 24 months: ",demo,ifelse(demo == 1," permit"," permits"),
        " covering an estimated ", homes, " dwelling"),
      paste0("Homes in private portfolios of 50+ units: ",round(measure$pct_private_portfolio_50_units[rows],1),"%"),
      paste0("Eviction pressure: ",round(measure$eviction_pressure_index[rows],1),"<br>"))
    for (expected in checks) {
      stopifnot(all(mapply(function(p, value) grepl(value, p, fixed = TRUE), popups, expected)))
    }
    stopifnot(!any(grepl("repeat (filing|status)|ambiguous|detected_repeat", popups, ignore.case = TRUE)))
    for (stream in c("structure_condition", "property_abatement")) {
      label <- if (stream == "structure_condition") "Structure-condition" else "Property-abatement"
      expected <- paste0(label, " score (0–100): ", round(measure[[stream]][rows], 1), " (",
        measure[[paste0(stream, "_recent")]][rows], " recent CODE folders)")
      stopifnot(all(mapply(function(p, value) grepl(value, p, fixed = TRUE), popups, expected)))
    }
  } else stopifnot(!any(ids %in% assigned$hex_id))
}
stopifnot(!anyDuplicated(seen), setequal(seen, grid$hex_id))
html <- paste(readLines(page, warn = FALSE), collapse = "\n")
stopifnot(!grepl("ews-dogs-head-zoom|development_boundary|Dog.s Head development|Zoom to Dog", html),
  nrow(grid) == 8031L,
  grepl(paste(format(nrow(assigned),big.mark=","),"of 8,031"), html, fixed = TRUE))
cat("Verified all grid geometries, eight cluster layers, popup scores and counts, and removal of the development controls.\n")
