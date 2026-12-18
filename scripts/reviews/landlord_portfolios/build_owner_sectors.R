suppressPackageStartupMessages(library(data.table))
source("R/ownership_sector.R")
setDTthreads(4)
cache <- "data/raw_parcels/ownership_research/landlord_mapper"
out <- "output/landlord_portfolio_review"
dir.create(out,showWarnings=FALSE,recursive=TRUE)
rules <- fread("config/ownership_sector_rules.csv")
stopifnot(!anyDuplicated(rules$rule_id))
projects <- fread("config/ownership_tepp_travis_2024.csv")
stopifnot(!anyDuplicated(projects$project_id))
projects[, address_key:=sector_site_key(source_address)]
panel <- as.data.table(readRDS("output/part2/ownership/parcel_ownership_snapshots.rds"))[
  support_status=="inside_hex_grid" & residential_units>0,
  .(parcel_id,tax_year,source_county,hex_id,residential_units,owner_names,owner_ids,
    is_corporate_owned,source_reconciliation_status,name_evidence_complete,source_name_may_be_truncated)]
stopifnot(!anyDuplicated(panel[,.(tax_year,parcel_id)]),nrow(projects)==152L)
regents <- list()
sites <- list()
for (year in 2024:2025) {
  raw <- fread(file.path(cache,sprintf("appraisal_rows_%d.csv",year)),colClasses="character",
               select=c("parcel_id","owner_name","owner_address","situs_address"))
  regents[[as.character(year)]] <- unique(raw[owner_name=="BOARD OF REGENTS OF THE" &
     grepl("^210 W 7TH ST( ATTN REAL ESTATE( OFFICE)?)? AUSTIN TX 78701$",owner_address),
     .(parcel_id,tax_year=year)])
  # The TEPP inventory is a Travis multifamily inventory.
  candidates <- panel[tax_year==year & source_county=="Travis" & residential_units>4,parcel_id]
  site <- unique(raw[parcel_id %chin% candidates,.(parcel_id,situs_address)])
  site[, address_key:=sector_site_key(situs_address)]
  sites[[as.character(year)]] <- site[,.(parcel_id,address_key,raw_situs=situs_address,tax_year=year)]
}
p <- classify_parcel_titles(panel,rules,rbindlist(regents))
site <- rbindlist(sites)
annual_keys <- unique(site[!is.na(address_key),.(parcel_id,address_key,tax_year)])
audit <- merge(projects,annual_keys[tax_year==2024,.(parcel_id,address_key)],
               by="address_key",all.x=TRUE,allow.cartesian=TRUE)
audit[, candidate_count:=uniqueN(na.omit(parcel_id)),by=project_id]
audit[, projects_on_key:=uniqueN(project_id),by=address_key]
audit[, status:=fcase(is.na(address_key),"incomplete_address",candidate_count==0L,"unmatched",
                      candidate_count!=1L | projects_on_key!=1L,"ambiguous_site",default="unique_2024_site")]
audit[, match_basis:=fifelse(status=="unique_2024_site","Unique numbered street and ZIP",NA_character_)]

reviews <- fread("config/ownership_tepp_parcel_reviews.csv",colClasses=c(parcel_id="character"))
stopifnot(!anyDuplicated(reviews[,.(tax_year,parcel_id)]),!anyDuplicated(reviews[,.(tax_year,project_id)]),
          identical(reviews$project,projects$project[match(reviews$project_id,projects$project_id)]),
          !nrow(reviews[!site,on=.(tax_year,parcel_id,reviewed_situs=raw_situs)]),
          !nrow(reviews[!p,on=.(tax_year,parcel_id,reviewed_owner=owner_names)]))
metadata <- unique(audit[,.(project_id,public_sponsor,project,source_address,address_key,candidate_count,projects_on_key)])
reviewed <- merge(reviews[tax_year==2024,.(project_id,parcel_id,match_basis=basis)],metadata,by="project_id")
reviewed[, status:="reviewed_2024_site"]
audit <- audit[!(project_id %in% reviewed$project_id & is.na(parcel_id))]
audit <- rbindlist(list(audit[!reviewed,on=.(project_id,parcel_id)],reviewed),use.names=TRUE)
matched <- audit[status %chin% c("unique_2024_site","reviewed_2024_site"),.(parcel_id,project_id,public_sponsor)]
stopifnot(!anyDuplicated(matched$parcel_id),!anyDuplicated(matched$project_id))
p[, `:=`(sector=title_sector,partnership_evidence=fifelse(title_sector=="public_private",
        "recorded_public_and_private_coowners",NA_character_),project_id=NA_integer_,public_sponsor=NA_character_)]
matched[, tax_year:=2024L]
p[matched,on=.(parcel_id,tax_year),`:=`(sector="public_private",partnership_evidence="documented_2024_site",
                                        project_id=i.project_id,public_sponsor=i.public_sponsor)]
prior <- merge(matched,p[tax_year==2024,.(parcel_id,prior_names=owner_names,prior_ids=owner_ids)],by="parcel_id")
later <- merge(prior,p[tax_year==2025,.(parcel_id,owner_names,owner_ids,title_sector)],by="parcel_id")
# For visually reviewed sites the source and appraisal road spelling or ZIP can
# differ. Check the observed parcel situs against its own preceding-year record.
site[, observed_situs:=sector_normalize(raw_situs)]
valid_site <- unique(site[!is.na(observed_situs) & nzchar(observed_situs),.(parcel_id,observed_situs,tax_year)])
stable_sites <- fintersect(valid_site[tax_year==2024,.(parcel_id,observed_situs)],
                          valid_site[tax_year==2025,.(parcel_id,observed_situs)])
later[, confirmed_2025:=parcel_id %chin% stable_sites$parcel_id & !is.na(prior_names) & nzchar(prior_names) &
        !is.na(owner_names) & prior_names==owner_names & !is.na(prior_ids) & nzchar(prior_ids) &
        !is.na(owner_ids) & prior_ids==owner_ids]
later[, evidence_2025:=fifelse(confirmed_2025,"2024_site_same_owner_and_address","2024_site_owner_or_address_unconfirmed")]
later[, `:=`(review_2025=NA_character_,source_2025=NA_character_,tax_year=2025L)]
current_reviews <- reviews[tax_year==2025]
stopifnot(!nrow(current_reviews[!later,on=.(tax_year,project_id,parcel_id)]),
          all(!is.na(current_reviews$source_url) & nzchar(current_reviews$source_url)))
later[current_reviews,on=.(tax_year,project_id,parcel_id),`:=`(confirmed_2025=TRUE,
    evidence_2025="reviewed_2025_project",review_2025=i.basis,source_2025=i.source_url)]
p[later,on=.(parcel_id,tax_year),`:=`(project_id=i.project_id,public_sponsor=i.public_sponsor,
   partnership_evidence=i.evidence_2025,
   sector=fcase(i.confirmed_2025,"public_private",title_sector=="presumed_private","unresolved",default=title_sector))]
ambiguous <- merge(audit[status=="ambiguous_site",.(project_id,public_sponsor,address_key,parcel_id)],
                   annual_keys,by=c("address_key","parcel_id"))
stopifnot(!any(ambiguous$parcel_id %chin% matched$parcel_id))
p[ambiguous,on=.(parcel_id,tax_year),`:=`(project_id=i.project_id,public_sponsor=i.public_sponsor,
    partnership_evidence="unconfirmed_shared_project_address",
    sector=fifelse(title_sector=="presumed_private","unresolved",title_sector))]
audit <- merge(audit,later[,.(project_id,parcel_id,confirmed_2025,evidence_2025,review_2025,source_2025)],by=c("project_id","parcel_id"),all.x=TRUE)
fwrite(audit[order(project_id,parcel_id)],file.path(out,"partnership_site_review.csv"))
stopifnot(!anyNA(p$sector),!anyDuplicated(p[,.(tax_year,parcel_id)]))
fwrite(p[order(tax_year,parcel_id),.(tax_year,source_county,parcel_id,hex_id,residential_units,title_sector,
       title_subtype,title_rule,sector,partnership_evidence,project_id,public_sponsor)],
       file.path(out,"parcel_owner_sectors.csv.gz"))
fwrite(p[,.(parcels=.N,units=sum(residential_units)),by=.(tax_year,source_county,sector,title_sector,title_rule,
       partnership_evidence)],file.path(out,"owner_sector_evidence.csv"))
fwrite(p[,.(parcels=.N,units=sum(residential_units)),by=.(tax_year,source_county,sector)][order(tax_year,source_county,sector)],
       file.path(out,"owner_sector_totals.csv"))
by_hex <- p[,.(parcels=.N,units=sum(residential_units)),by=.(tax_year,hex_id,sector)]
by_hex[, share_of_all_units:=units/sum(units),by=.(tax_year,hex_id)]
stopifnot(max(abs(by_hex[,sum(share_of_all_units),by=.(tax_year,hex_id)]$V1-1))<1e-10)
fwrite(by_hex[order(tax_year,hex_id,sector)],file.path(out,"owner_sector_by_hex.csv"))
saveRDS(p[,.(tax_year,parcel_id,sector,title_sector)],file.path(cache,"parcel_owner_sectors.rds"))

inventories <- list()
compositions <- list()
for (year in 2024:2025) for (method in c("archived_filings","appraisal_only")) {
  annual <- p[tax_year==year,.(parcel_id,sector,title_sector)]
  edge_file <- file.path(cache,sprintf("portfolio_edges_%s_%s.rds",year,method))
  if(!file.exists(edge_file)) stop("Run build_groups.R to generate ",edge_file)
  edge <- readRDS(edge_file)
  labels <- sector_components(edge$records,edge$links,annual[,.(parcel_id,sector)])
  all <- merge(readRDS(file.path(cache,sprintf("members_%s_%s.rds",year,method))),annual,by="parcel_id")
  stopifnot(nrow(all)==nrow(annual))
  all <- merge(all,labels,by="parcel_id",all.x=TRUE)
  # A retained sector component is contained in an all-owner component except
  # when an initially multi-assigned receiving parcel becomes unambiguous.
  sizes <- all[!is.na(sector_component),.(properties=sum(sector_properties),parcels=.N,
     units=sum(residential_units),counties=uniqueN(source_county),
     sector_portfolio_id=paste(year,sector[1L],min(parcel_id),sep="-")),
     by=.(sector_component,sector)]
  stopifnot(!anyDuplicated(sizes$sector_component))
  all <- merge(all,sizes[,.(sector_component,sector_portfolio_id,
                           sector_portfolio_properties=properties,sector_portfolio_units=units)],
               by="sector_component",all.x=TRUE)
  stopifnot(!anyDuplicated(all$parcel_id),all(is.na(all[sector=="unresolved",sector_portfolio_id])),
            isTRUE(all.equal(sum(sizes$units),all[!is.na(sector_portfolio_id),sum(residential_units)])))
  names_by_parcel <- p[tax_year==year & (is_corporate_owned %in% TRUE | title_sector=="public") &
                      !is.na(owner_names),.(parcel_id,owner_names)]
  name_units <- merge(all[!is.na(sector_portfolio_id),.(parcel_id,sector_portfolio_id,residential_units)],
                      names_by_parcel,by="parcel_id")[,.(named_units=sum(residential_units)),by=.(sector_portfolio_id,owner_names)]
  lead_names <- name_units[order(-named_units,owner_names),.(largest_recorded_corporate_or_public_owner=first(owner_names)),
                           by=sector_portfolio_id]
  sizes <- merge(sizes,lead_names,by="sector_portfolio_id",all.x=TRUE)
  sizes[, `:=`(method=method,tax_year=year)]
  inventories[[paste(year,method)]] <- sizes[,!"sector_component"]
  compositions[[paste(year,method)]] <- all[!is.na(portfolio_id),
      .(properties=sum(properties),units=sum(residential_units),parcels=.N),
      by=.(tax_year,method,portfolio_id,sector)]
  saveRDS(all[,.(tax_year,parcel_id,sector,title_sector,sector_portfolio_id,
                 sector_portfolio_properties,sector_portfolio_units)],
          file.path(cache,sprintf("sector_members_%s_%s.rds",year,method)))
}
fwrite(rbindlist(inventories)[order(tax_year,method,sector,-units)],file.path(out,"sector_portfolios.csv"))
fwrite(rbindlist(compositions)[order(tax_year,method,portfolio_id,sector)],file.path(out,"portfolio_sector_composition.csv"))
