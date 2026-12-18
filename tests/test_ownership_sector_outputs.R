suppressPackageStartupMessages(library(data.table))
setDTthreads(4)
out <- "output/landlord_portfolio_review"
cache <- "data/raw_parcels/ownership_research/landlord_mapper"
panel <- as.data.table(readRDS("output/part2/ownership/parcel_ownership_snapshots.rds"))[
  support_status=="inside_hex_grid" & residential_units>0,.(tax_year,parcel_id,residential_units)]
p <- fread(cmd=paste("gzip -dc",shQuote(file.path(out,"parcel_owner_sectors.csv.gz"))),
           colClasses=c(parcel_id="character"))
stopifnot(!anyDuplicated(p[,.(tax_year,parcel_id)]),fsetequal(p[,.(tax_year,parcel_id)],panel[,.(tax_year,parcel_id)]),
          all(p$sector %chin% c("public","public_private","presumed_private","unresolved")))
panel <- merge(panel,p[,.(tax_year,parcel_id,sector)],by=c("tax_year","parcel_id"))
sites <- fread(file.path(out,"partnership_site_review.csv"),colClasses=c(parcel_id="character"))
matched <- sites[status %chin% c("reviewed_2024_site","unique_2024_site")]
stopifnot(!anyDuplicated(matched$project_id),!anyDuplicated(matched$parcel_id),
          all(p[tax_year==2024][matched,on="parcel_id",sector]=="public_private"),
          all(p[tax_year==2025][matched[confirmed_2025==TRUE],on="parcel_id",sector]=="public_private"),
          nrow(sites[evidence_2025=="reviewed_2025_project" & !is.na(source_2025)])==3L,
          all(p[partnership_evidence=="unconfirmed_shared_project_address",sector]!="presumed_private"))

inventory <- fread(file.path(out,"sector_portfolios.csv"))
for (y in 2024:2025) for (m in c("archived_filings","appraisal_only")) {
  members <- readRDS(file.path(cache,sprintf("sector_members_%s_%s.rds",y,m)))
  verified <- merge(members,panel[tax_year==y],by=c("tax_year","parcel_id","sector"))
  stopifnot(nrow(verified)==nrow(panel[tax_year==y]),!anyDuplicated(verified$parcel_id),
            !any(!is.na(verified[sector=="unresolved",sector_portfolio_id])))
  totals <- verified[!is.na(sector_portfolio_id),.(actual_units=sum(residential_units),accounts=.N),
                     by=.(sector_portfolio_id,sector)]
  check <- merge(totals,inventory[tax_year==y & method==m],by=c("sector_portfolio_id","sector"),all=TRUE)
  stopifnot(!anyDuplicated(check$sector_portfolio_id),all(abs(check$units-check$actual_units)<1e-7),
            all(check$accounts==check$parcels))
}
metrics <- fread(file.path(out,"cluster_comparison.csv"))
for (s in c("current_2026","paired_2025","paired_2026_fixed")) {
  refs <- c(private_corporate_share="corporate_share",archived_filings_private_units_100="archived_filings_units_100",
            archived_filings_private_properties_10="archived_filings_properties_10")
  for (v in names(refs)) {
    x <- metrics[sample==s & variant==v & reference==refs[[v]]]
    stopifnot(nrow(x)==1L,x$changed>=0L,x$changed<=x$hexes)
  }
}
cat("Sector assignments, annual project evidence, portfolio inventories and paired comparisons verified.\n")
