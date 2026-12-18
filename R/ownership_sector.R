# Evidence about the recorded owner is independent of corporate form and of the
# other members of a LandlordMapper component.
sector_normalize <- function(x) trimws(gsub("[^A-Z0-9]+", " ", toupper(x)))

classify_owner_names <- function(names, rules) {
  keys <- sector_normalize(names)
  result <- data.table::data.table(owner_name=names, normalized_name=keys, rule_id=NA_character_,
                                   title_sector="presumed_private", subtype="other_named_owner")
  for (i in seq_len(nrow(rules))) {
    ix <- which(is.na(result$rule_id) & grepl(rules$owner_name_regex[i], keys, perl=TRUE))
    for (field in c("rule_id","subtype")) data.table::set(result, ix, field, rules[[field]][i])
    data.table::set(result, ix, "title_sector", rules$sector[i])
  }
  result[is.na(normalized_name) | !nzchar(normalized_name), `:=`(rule_id="missing_name", title_sector="unresolved", subtype="missing_name")]
  result[is.na(rule_id), rule_id:="other_named_owner"]
  result
}

# Same full street and ZIP only. The substitutions standardize common Austin
# road names, never remove a street number, and never expand an address range.
sector_site_key <- function(x) {
  zip <- ifelse(grepl("[0-9]{5}(-[0-9]{4})?\\s*$",x),
                sub(".*?([0-9]{5})(-[0-9]{4})?\\s*$","\\1",x,perl=TRUE),NA_character_)
  street <- sub(",?\\s+(AUSTIN|PFLUGERVILLE|MANOR|DEL VALLE|CEDAR PARK|ROUND ROCK|BUDA|WEST LAKE HILLS)(,?\\s+(TX|TEXAS))?.*$",
                "",toupper(x),perl=TRUE)
  street <- sector_normalize(street)
  terms <- c("INTERSTATE (HIGHWAY |HWY )?35|I 35|IH 35|IH35"="IH35",
             "FRONTAGE (ROAD|RD)|SERVICE (ROAD|RD)|SVRD"="SVRD",
             "MOPAC (EXPRESSWAY|EXPY|EXPRESS WAY)"="MOPAC EXPY",
             "CAPITAL OF (TEXAS|TX)"="CAPITAL OF TEXAS",
             "HIGHWAY"="HWY","NORTH"="N","SOUTH"="S","EAST"="E","WEST"="W",
             "STREET"="ST","ROAD"="RD","LANE"="LN","AVENUE"="AVE","DRIVE"="DR",
             "BOULEVARD"="BLVD","TRAIL"="TRL","CIRCLE"="CIR","PARKWAY"="PKWY")
  for(pat in names(terms)) street <- gsub(paste0("\\b(",pat,")\\b"),terms[[pat]],street,perl=TRUE)
  ifelse(!is.na(zip) & grepl("^[0-9]+ ",street),paste(zip,street),NA_character_)
}

classify_parcel_titles <- function(p, rules, regents_verified) {
  # The certified snapshot keeps distinct named co-owners separated by semicolons.
  sets <- unique(p[,.(owner_names)])
  parts <- sets[,.(owner_name=if(is.na(owner_names) || !nzchar(trimws(owner_names))) NA_character_ else
                     trimws(strsplit(owner_names,";",fixed=TRUE)[[1L]])),by=owner_names]
  joint <- parts[grepl(" & ",owner_name,fixed=TRUE)]
  if(nrow(joint)) {
    pieces <- joint[,.(piece=trimws(strsplit(owner_name," & ",fixed=TRUE)[[1L]])),by=.(owner_names,owner_name)]
    agency <- classify_owner_names(unique(pieces$piece),rules)[title_sector=="public",owner_name]
    expand <- unique(pieces[piece %chin% agency,.(owner_names,owner_name)])
    parts <- rbind(parts[!expand,on=.(owner_names,owner_name)],
                   pieces[expand,on=.(owner_names,owner_name),.(owner_names,owner_name=piece)])
  }
  names <- classify_owner_names(unique(parts$owner_name),rules)
  parts <- names[parts,on="owner_name"]
  titles <- parts[,.(title_sector=if(all(c("public","presumed_private") %in% title_sector)) "public_private"
                            else if(any(title_sector=="unresolved")) "unresolved" else first(title_sector),
                     title_rule=paste(sort(unique(rule_id)),collapse="|"),
                     title_subtype=paste(sort(unique(subtype)),collapse="|")),by=owner_names]
  result <- merge(p,titles,by="owner_names",all.x=TRUE)
  result[is.na(title_sector),`:=`(title_sector="unresolved",title_rule="missing_name",title_subtype="missing_name")]
  result[regents_verified,on=.(tax_year,parcel_id),title_rule:=fifelse(title_rule=="regents_short",
                                                                      "ut_regents_with_mailing",title_rule)]
  result[title_rule=="ut_regents_with_mailing",`:=`(title_sector="public",title_subtype="public_education")]
  result[(title_sector=="presumed_private" & (source_name_may_be_truncated %in% TRUE |
           !name_evidence_complete %in% TRUE)) | source_reconciliation_status %in%
           c("owner_disagreement_certified_retained","gis_duplicate_conflict"),
         `:=`(title_sector="unresolved",title_rule="incomplete_or_conflicting_owner_evidence",
              title_subtype="incomplete_or_conflicting_owner_evidence")]
  result
}

# Restrict qualifying edges, then recreate the site ties. Removing a public
# member from the size total alone would still allow it to join private owners.
sector_components <- function(records, links, parcel_sectors) {
  records <- merge(records,parcel_sectors,by="parcel_id",all.x=TRUE,sort=FALSE)
  setorder(records,row)
  stopifnot(identical(records$row,seq_len(nrow(records))),!anyNA(records$sector))
  site_sector <- unique(records[,.(site,sector)])
  stopifnot(!anyDuplicated(site_sector$site))
  src_sector <- site_sector$sector[match(links$src,site_sector$site)]
  edges <- links[src_sector!="unresolved" & src_sector==records$sector[links$row]]
  ties <- records[site %in% edges$src,.(src=site,row)]
  edges <- unique(rbind(edges,ties))
  g <- igraph::graph_from_data_frame(edges[,.(source=paste0("s",src),dest=paste0("r",row))],directed=FALSE)
  membership <- igraph::components(g)$membership
  records[, component := as.integer(membership[paste0("r",row)])]
  identified <- unique(records[!is.na(component),.(parcel_id,sector,component,situs_address)])
  stopifnot(!nrow(identified[,.(n=uniqueN(sector)),by=component][n>1L]))
  identified[,.(sector_component=if(uniqueN(component)==1L) first(component) else NA_integer_,
               sector_properties=uniqueN(situs_address)),by=parcel_id]
}
