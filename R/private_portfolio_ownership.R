# Each annual sector-specific graph spans the complete positive-unit EWS
# footprint. Apply the model's evidence mask only after sizing the portfolios.
private_portfolio_member_paths <- function(years = 2024:2025) {
  file.path("data/raw_parcels/ownership_research/landlord_mapper",
            sprintf("sector_members_%d_archived_filings.rds", years))
}

private_portfolio_shares <- function(panel, members, common_support) {
  p <- data.table::as.data.table(panel)[support_status == "inside_hex_grid" & residential_units > 0,
    .(tax_year, parcel_id, hex_id, residential_units, is_corporate_owned, has_financialized_owner, common_owner_support)]
  m <- data.table::as.data.table(members)
  keys <- c("tax_year", "parcel_id")
  stopifnot(!anyDuplicated(p[, ..keys]), !anyDuplicated(m[, ..keys]),
            data.table::fsetequal(p[, ..keys], m[, ..keys]), !anyNA(m$sector))
  p <- merge(p, m, by = keys)
  linked <- p[!is.na(sector_portfolio_id)]
  checked <- linked[, .(sectors = data.table::uniqueN(sector), sizes = data.table::uniqueN(sector_portfolio_units),
                       expected = sum(residential_units), linked_size = sector_portfolio_units[1]),
                    by = .(tax_year, sector_portfolio_id)]
  stopifnot(all(checked$sectors == 1L & checked$sizes == 1L & abs(checked$expected - checked$linked_size) < 1e-7),
            identical(is.na(p$sector_portfolio_units), is.na(p$sector_portfolio_id)))
  p <- if (common_support) p[common_owner_support == TRUE] else
    p[!is.na(is_corporate_owned) & !is.na(has_financialized_owner)]
  p[, .(portfolio_observed_units = sum(residential_units),
        private_portfolio_50_units = sum(residential_units[which(sector == "presumed_private" & sector_portfolio_units >= 50)]),
        private_portfolio_100_units = sum(residential_units[which(sector == "presumed_private" & sector_portfolio_units >= 100)]),
        private_corporate_units = sum(residential_units[sector == "presumed_private" & is_corporate_owned])),
    by = .(tax_year, hex_id)]
}

attach_private_portfolio_shares <- function(features, shares, denominator, usable) {
  index <- match(paste(features$tax_year, features$hex_id), paste(shares$tax_year, shares$hex_id))
  observed <- shares$portfolio_observed_units[index]
  observed[is.na(index)] <- 0
  stopifnot(!anyDuplicated(shares[, c("tax_year", "hex_id"), with=FALSE]),
            isTRUE(all.equal(as.numeric(denominator), observed, tolerance=1e-10)),
            !anyNA(usable), all(observed[usable] > 0))
  for (field in c("private_portfolio_50_units", "private_portfolio_100_units", "private_corporate_units")) {
    units <- shares[[field]][index]
    units[is.na(index)] <- 0
    features[[field]] <- units
    features[[paste0("pct_", field)]] <- ifelse(usable, 100 * units / observed, NA_real_)
  }
  features$ownership_portfolio_method <- "archived_filings_presumed_private"
  features
}
