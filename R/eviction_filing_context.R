# Filing composition is attached only to reporting outputs, after scoring.
eviction_filing_context_path <- "output/eviction_filing_context/filing_shares_by_hex.csv"

read_eviction_filing_context <- function(cutoff, hex_ids, expected_cases) {
  context <- read.csv(eviction_filing_context_path)
  context <- context[context$cutoff == as.character(cutoff), ]
  rows <- match(hex_ids, context$hex_id)
  stopifnot(length(cutoff) == 1L, !anyDuplicated(context$hex_id), !anyNA(rows))
  context <- context[rows, setdiff(names(context), c("cutoff", "hex_id")), drop=FALSE]
  total <- context$eviction_cases_latest_12mo
  positive <- !is.na(total) & total > 0
  stopifnot(identical(as.integer(expected_cases), as.integer(total)))
  for (group in c("detected_repeat", "ambiguous")) {
    count <- context[[paste0("eviction_", group, "_cases_latest_12mo")]]
    share <- context[[paste0("eviction_", group, "_share_latest_12mo")]]
    stopifnot(identical(is.na(count), is.na(total)), identical(is.na(share), !positive),
              all(count >= 0 & count <= total, na.rm=TRUE),
              all(abs(share[positive] - count[positive]/total[positive]) < 1e-12))
  }
  stopifnot(all(context$eviction_detected_repeat_cases_latest_12mo +
                context$eviction_ambiguous_cases_latest_12mo <= total, na.rm=TRUE))
  context
}
