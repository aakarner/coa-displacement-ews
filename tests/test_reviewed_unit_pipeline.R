# A new unit review must invalidate every selected measure that consumes units.
suppressPackageStartupMessages({library(targets); library(igraph)})
n <- tar_network()
g <- graph_from_data_frame(n$edges, directed = TRUE)
stopifnot(is_dag(g))
consumers <- c("promoted_unit_surface", "corporate_features", "eviction_property_geography",
  "paired_eviction_snapshots", "paired_311_snapshots", "paired_acs_snapshots",
  "part2_ownership_snapshots", "paired_ownership_index", "current_measurement", "current_features")
stopifnot(all(is.finite(distances(g, v = "reviewed_unit_property_inputs", to = consumers, mode = "out"))))
paired <- c("paired_eviction_snapshots", "paired_311_snapshots", "paired_acs_snapshots", "paired_ownership_index")
stopifnot(all(is.finite(distances(g, v = paired, to = "current_measurement", mode = "out"))))
cat("Reviewed-unit inputs invalidate the selected parcel-dependent measures and current features; target graph is acyclic.\n")
# Both fits must see the same reviewed geography, cases, weights and portfolios.
inputs <- c("current_austin_jurisdiction_boundary","reviewed_unit_property_inputs",
            "paired_demolition_inputs","code_folder_sources","portfolio_sector_inputs",
            "paired_amenity_inputs")
fits <- c("part1_cluster_analysis","paired_cluster_comparison")
stopifnot(all(is.finite(distances(g,v=inputs,to=fits,mode="out"))),
  all(is.finite(distances(g,v="eviction_filing_context",to=c("part1_validation","paired_cluster_comparison"),mode="out"))),
  !is.finite(distances(g,v="eviction_filing_context",to="part1_visualizations",mode="out")[1]))
cat("Verified shared inputs for both fits and a separate analytical filing breakdown.\n")
stopifnot(all(is.finite(distances(g, v=c("map_orientation_reference",
  "land_use_unit_classification_audit","nonresidential_unit_reconciliation_audit"),
  to="paired_feature_matrix",mode="out"))))
