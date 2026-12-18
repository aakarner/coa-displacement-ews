# Run after prepare_appraisals.py from the EWS root. Run the same rules
# separately in each year; no earlier-year group assignment is carried forward.
suppressPackageStartupMessages({library(data.table); library(igraph)})
setDTthreads(4)
cache <- "data/raw_parcels/ownership_research/landlord_mapper"
out <- "output/landlord_portfolio_review"
dir.create(out, recursive = TRUE, showWarnings = FALSE)
paths <- file.path(cache, c("final_output_helper_functions.R", "owners_info_total.csv",
                            "owners_data_total_reduced.csv"))
expected <- c("b63cb8619d237e50477c57327c3d5de9ee04e817ecf1f557d3df80324e130a1a",
              "7d77136b80710bb11e2b80cc68cbd76173fcc596ee0ca70c90d2ee85ee7015a1",
              "a29d163369dbf256278b105ca0b9d39783d158e1b172a2d979a0e180a6cf5a8e")
stopifnot(identical(unname(vapply(paths, digest::digest, "", file=TRUE, algo="sha256")), expected))
source(paths[1], local = TRUE)
source("scripts/reviews/landlord_portfolios/cosine.R")
stopifnot(identical(similar_bigrams(c("AAAAB","AAAAB","ZZZXY"),c(1L,1L),c(2L,3L)),c(TRUE,FALSE)))
panel <- as.data.table(readRDS("output/part2/ownership/parcel_ownership_snapshots.rds"))
panel <- panel[support_status == "inside_hex_grid" & residential_units > 0]
stopifnot(!anyDuplicated(panel[, .(tax_year,parcel_id)]))
names_used <- c("owner_name_scraped", "owner_name", "corp_business_name", "corp_registered_agent_name")
addresses <- c("owner_address_scraped", "owner_address", "corp_mail_address","corp_registered_agent_mail_add")
filing <- c(setdiff(names_used,"owner_name"),setdiff(addresses,"owner_address"))
key_name <- function(x) gsub("[^[:alnum:]]", "", toupper(x))
clean_addr <- function(x) {
  u <- unique(x)
  unname(address_clean(data.frame(x=u), "x"))[match(x,u)]
}
apply_clean <- function(x, patterns) {
  u <- unique(x)
  unname(name_clean(agent_string_sub(toupper(u), patterns)))[match(x,u)]
}

# Compare the indexed decisions with direct delimiter-regex counts on a
# reproducible slice covering single, multiple and fuzzy-supported votes.
check_edges <- function(pairs, x, fp) {
  check <- pairs[,head(.SD,12L),by=.(votes,fuzzy_match)]
  names_to_match <- c(names_used, "owner_name")
  for(i in seq_len(nrow(check))) {
    r <- check$row[i]
    src <- check$src[i]
    query_rows <- x[site==src]
    direct_votes <- function(fields, min_length) {
      values <- unique(unlist(query_rows[,fields,with=FALSE], use.names=FALSE))
      values <- values[!is.na(values) & nchar(values)>min_length]
      if (!length(values)) return(0L)
      dest <- paste0("_",paste(unlist(x[r,fields,with=FALSE],use.names=FALSE),collapse="__"),"_")
      stringi::stri_count_regex(dest,paste0("_",paste(values,collapse="_|_"),"_"))
    }
    stopifnot(direct_votes(names_to_match,10L)+direct_votes(addresses,22L)==check$votes[i])
    a <- unname(fp[as.character(src)])
    b <- unname(fp[as.character(x$site[r])])
    if(check$votes[i]==1L && src!=x$site[r] && !anyNA(c(a,b)) && min(nchar(c(a,b)))>11L) {
      grams <- function(s) {
        bytes <- as.integer(charToRaw(enc2utf8(s)))
        table(256L*head(bytes,-1L)+tail(bytes,-1L))
      }
      u <- grams(a); v <- grams(b); shared <- intersect(names(u),names(v))
      cosine <- sum(as.numeric(u[shared])*as.numeric(v[shared])) /
        sqrt(sum(as.numeric(u)^2)*sum(as.numeric(v)^2))
      stopifnot((cosine>.75)==check$fuzzy_match[i])
    }
  }
}
get_inputs <- function(year) {
  p <- panel[tax_year == year, .(parcel_id, source_county, hex_id, residential_units, is_corporate_owned)]
  p[, candidate := is_corporate_owned %in% TRUE | residential_units > 4]
  raw <- fread(file.path(cache, sprintf("appraisal_rows_%s.csv",year)), colClasses="character", na.strings="")
  raw <- unique(raw[p, on="parcel_id", nomatch=0L])
  raw[, rid := .I]
  raw[, legal := key_name(owner_name)]
  f <- fread(paths[if(year == 2024) 2 else 3], colClasses="character", na.strings=c("", "NA"))
  if(year==2024) setnames(f,c("owner_name","owner_name.y","owner_mail_address"),
                          c("owner_name_scraped","owner_name","owner_address_scraped"))
  f <- f[situs_year==as.character(year) & !is.na(corp_TTN)]
  f[, legal := key_name(owner_name)]
  f[, owner_zip := substr(owner_addrZip,1,5)]
  for (col in filing) set(f, which(is.na(f[[col]]) | trimws(f[[col]]) %chin%
    c("","NA","NOT AVAILABLE","Not Available","NONE")), col, NA_character_)
  cand <- raw[is_corporate_owned == TRUE & !is.na(legal) & nzchar(legal)]
  direct <- merge(cand[,.(rid,parcel_id,owner_id,legal)], f,
                  by.x=c("parcel_id","owner_id","legal"),by.y=c("situs_pID","owner_ID","legal"),
                  allow.cartesian=TRUE)[,c("rid",filing),with=FALSE]
  # Match other appraisal accounts only on full recorded name and mailing ZIP,
  # when the archived key maps to a single state taxpayer number.
  dict <- f[!is.na(owner_zip) & grepl("^[0-9]{5}$",owner_zip)]
  keys <- unique(dict[,.(legal,owner_zip,corp_TTN)])[, .N, by=.(legal,owner_zip)][N==1L]
  dict <- unique(dict[keys,on=.(legal,owner_zip),c("legal","owner_zip",filing),with=FALSE])
  transfer <- merge(cand[!rid %in% direct$rid,.(rid,legal,owner_zip)],dict,
                    by=c("legal","owner_zip"), allow.cartesian=TRUE)[,c("rid",filing),with=FALSE]
  extra <- unique(rbindlist(list(direct,transfer)))
  x <- merge(raw,extra,by="rid",all.x=TRUE,allow.cartesian=TRUE,sort=FALSE)
  setorder(x,rid)
  x[, registry := rowSums(!is.na(.SD)) > 0L, .SDcols=filing]
  x[, site := .GRP, by=.(parcel_id,situs_address)]
  x[, query := candidate & !is.na(situs_address) & grepl("^[[:digit:]]",situs_address)]
  x
}

build_groups <- function(x, year, method) {
  if(method == "appraisal_only"){
    x <- unique(x[,setdiff(names(x), c(filing,"registry")),with=FALSE])
    for(col in filing) set(x,j=col,value=NA_character_)
    x[,registry := FALSE]
  }
  message(year, " ",method,": preparing evidence")
  for(col in addresses) set(x,j=col,value=clean_addr(x[[col]]))
  # No county tax-protest agent feed in the EWS. Registry agents remain separate.
  x[, `:=`(agent_name=NA_character_,agent_address=NA_character_)]
  q <- x[query==TRUE]
  clean_patterns <- reg_agent_string_gen(as.data.frame(x),100)
  fuzzy_patterns <- reg_agent_string_gen(as.data.frame(q),10)
  message("Preparing site fingerprints")
  fingerprint_fields <- c("owner_name","owner_address","corp_business_name","corp_mail_address",
    "corp_registered_agent_name","corp_registered_agent_mail_add","owner_address_scraped","owner_name_scraped")
  prints <- q[,.(s=paste(unique(na.omit(unlist(lapply(.SD, function(z) unique(toupper(z))),
                          use.names=FALSE))),collapse=" ")),by=site,.SDcols=fingerprint_fields]
  prints[, s := clean_addr(name_clean(agent_string_sub(agent_string_sub(s, fuzzy_patterns$addresses),
                                                       fuzzy_patterns$names)))]
  rm(q)
  message("Cleaning record fields")
  x[, row := .I]
  for(col in names_used) set(x,j=col,value=apply_clean(clean_addr(x[[col]]),clean_patterns$names))
  for(col in addresses) set(x,j=col,value=apply_clean(x[[col]],clean_patterns$addresses))
  message("Indexing candidate matches")

  # Index exact field matches. Distinct query values are checked against each
  # target row independently, including two votes for its appraisal owner name.
  fields <- c(names_used,addresses)
  tokens <- melt(x[,c("row","site","query",fields),with=FALSE],
                 id.vars=c("row","site","query"),variable.factor=FALSE,na.rm=TRUE)
  tokens[, kind := fifelse(variable %chin% names_used,"name","address")]
  tokens <- tokens[(kind=="name" & nchar(value)>10L) | (kind=="address" & nchar(value)>22L)]
  send <- unique(tokens[query==TRUE,.(src=site,kind,value)])
  recv <- tokens[,.(weight=sum(1L+(variable=="owner_name"))),by=.(row,kind,value)]
  pairs <- merge(send,recv,by=c("kind","value"),allow.cartesian=TRUE)[,.(votes=sum(weight)),by=.(src,row)]
  pairs[, dest := x$site[row]]
  fuzzy <- unique(pairs[votes==1L & src!=dest,.(a=pmin(src,dest),b=pmax(src,dest))])
  fp <- setNames(prints$s, prints$site)
  fuzzy[, `:=`(left=fp[as.character(a)],right=fp[as.character(b)])]
  fuzzy <- fuzzy[nchar(left)>11L & nchar(right)>11L & !is.na(left) & !is.na(right)]
  strings <- unique(c(fuzzy$left,fuzzy$right))
  fuzzy <- fuzzy[similar_bigrams(strings,match(left,strings),match(right,strings))]
  pairs[, fuzzy_match := FALSE]
  pairs[fuzzy,on=.(src=a,dest=b), fuzzy_match := TRUE]
  pairs[fuzzy,on=.(src=b,dest=a), fuzzy_match := TRUE]
  check_edges(pairs,x,fp)
  edges <- pairs[votes>1L | fuzzy_match,.(src,row)]
  # Retain qualifying links before adding the within-site evidence ties.
  # Sector-specific graphs can then remove public bridges and rebuild ties
  # only for sites that still have a qualifying neighbor.
  saveRDS(list(records=x[,.(row,site,parcel_id,situs_address)],links=edges),
          file.path(cache,sprintf("portfolio_edges_%s_%s.rds",year,method)))
  # A sending site ties its evidence rows together. A receiving-only parcel
  # retains the original row granularity until ambiguity is checked below.
  participating <- unique(edges$src)
  edges <- unique(rbind(edges,x[site %in% participating,.(src=site,row)]))
  graph <- graph_from_data_frame(edges[,.(site=paste0("s",src),record=paste0("r",row))],directed=FALSE)
  components <- components(graph)$membership
  x[,group := as.integer(components[paste0("r",row)])]
  sites <- x[,.(eligible=any(query), registry=any(registry), groups=uniqueN(na.omit(group)),
                group=if(uniqueN(na.omit(group))==1L) first(na.omit(group)) else NA_integer_,
                properties=uniqueN(situs_address[!is.na(group)])),by=parcel_id]
  sites[groups!=1L,group:=NA_integer_]
  sites <- merge(panel[tax_year==year,.(parcel_id,source_county,residential_units,hex_id,
                 is_corporate_owned)],sites,by="parcel_id",all.x=TRUE)
  sites[is.na(eligible),eligible:=FALSE]
  sites[is.na(registry),registry:=FALSE]
  sizes <- sites[!is.na(group),.(properties=sum(properties),parcels=.N,units=sum(residential_units),
    counties=uniqueN(source_county),anchor=min(parcel_id)),by=group]
  # Stable ordering within a single run. The anchor carries no cross-year identity claim.
  sizes[, portfolio_id := paste(year,anchor,sep="-")]
  sites <- merge(sites,sizes[,.(group,portfolio_id,portfolio_properties=properties,portfolio_units=units)],
                 by="group",all.x=TRUE)
  sizes[, `:=`(tax_year=year,method=method)]
  sites[, `:=`(tax_year=year,method=method)]
  stopifnot(!anyDuplicated(sites$parcel_id),sum(sizes$parcels)==sites[!is.na(group),.N],
            isTRUE(all.equal(sum(sizes$units),sites[!is.na(group),sum(residential_units)])))
  fwrite(sizes[,!"group"][order(-units)], file.path(out,sprintf("portfolios_%s_%s.csv",year,method)))
  saveRDS(sites,file.path(cache,sprintf("members_%s_%s.rds",year,method)))
  message(year," ",method,": ",nrow(sizes)," portfolios")
}
args <- commandArgs(trailingOnly=TRUE)
years <- if(length(args)) as.integer(args[1]) else 2024:2025
methods <- if(length(args)>1L) args[2] else c("archived_filings","appraisal_only")
stopifnot(all(years %in% 2024:2025),all(methods %in% c("archived_filings","appraisal_only")))
for(year in years){
  inputs <- get_inputs(year)
  for(method in methods) build_groups(copy(inputs),year,method)
}
