suppressPackageStartupMessages(library(data.table))
source("R/ownership_sector.R")
rules <- fread("config/ownership_sector_rules.csv")
nm <- c("CITY OF AUSTIN","HOUSING AUTHORITY OF THE","TCHFC EASTON PARK LAND LLC",
        "AH4R I TX LLC","CITY OF AUSTIN; AH4R I TX LLC","CITY OF AUSTIN & EXAMPLE LLC",
        "CITY OF AUSTIN HEIGHTS LLC","UNIVERSITY OF TEXAS SIG EP FO","PRIVATE HOUSING LLC",
        "BOARD OF REGENTS OF THE","BOARD OF REGENTS OF THE",NA_character_,
        "EXAMPLE LLC ET AL","CLIPPED PRIVATE E","TRAVIS COUNTY MEDICAL SOCIETY",
        "AUSTIN AFFORDABLE HOUSING CORP","FEDERAL NATIONAL MORTGAGE ASSOCIATION",
        "TEXAS PARKS  WILDLIFE DEPARTMENT","CITY OF AUSTIN; STATE OF TEXAS")
p <- data.table(tax_year=2024L,parcel_id=as.character(seq_along(nm)),owner_names=nm,
                source_reconciliation_status=NA_character_,source_name_may_be_truncated=FALSE,
                name_evidence_complete=TRUE)
p[owner_names=="CLIPPED PRIVATE E",source_name_may_be_truncated:=TRUE]
ans <- classify_parcel_titles(p,rules,data.table(tax_year=2024L,parcel_id="10"))
expected <- c("public","public","public","presumed_private","public_private","public_private","unresolved",
             "presumed_private","presumed_private","public","unresolved","unresolved","unresolved",
             "unresolved","presumed_private","public","unresolved","public","public")
stopifnot(identical(ans$title_sector[match(p$parcel_id,ans$parcel_id)],expected))
keys <- sector_site_key(c("9999 Example St, Austin, TX 78723","9999 EXAMPLE STREET AUSTIN TX 78723",
                          "Example St, Austin, TX 78723","9999 Example St, Austin, TX"))
stopifnot(keys[1]==keys[2],all(is.na(keys[3:4])))
# A -> B -> C is a real connection in the full graph. B is a public parcel.
# D's only qualifying link goes to B, so D also loses its sending-site tie.
r <- data.table(row=1:4,site=1:4,parcel_id=LETTERS[1:4],situs_address=LETTERS[1:4])
links <- data.table(src=c(1L,1L,2L,3L,4L),row=c(1L,2L,3L,3L,2L))
s <- data.table(parcel_id=LETTERS[1:4],sector=c("presumed_private","public","presumed_private","presumed_private"))
a <- sector_components(r,links,s)
stopifnot(setequal(a$parcel_id,c("A","C")),uniqueN(a$sector_component)==2L)
s[,sector:="public"]
a <- sector_components(r,links,s)
stopifnot(nrow(a)==4L,uniqueN(a$sector_component)==1L)
s[,sector:="unresolved"]
stopifnot(nrow(sector_components(r,links,s))==0L)
cat("Owner-sector rules, joint titles, address keys and sector-restricted linkage passed.\n")
