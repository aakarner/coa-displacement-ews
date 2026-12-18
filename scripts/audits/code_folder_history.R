# Run from the project root after fetch_code_folder_overlap.py:
# Rscript scripts/audits/code_folder_history.R /path/to/CC_Folders_2016_2026.xlsx
suppressPackageStartupMessages({
  library(data.table)
  library(Matrix)
  library(glmnet)
})
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 1L)
folders <- as.data.table(readxl::read_excel(args[1], col_types = c(rep("text", 6), "date", "text", "text")))
stopifnot(!anyNA(folders$FOLDERRSN), !anyDuplicated(folders$FOLDERRSN))
folder_file <- function(name) paste0("output/311_code_history_", name, ".csv")
normalize <- function(x) trimws(gsub("[[:space:]]+", " ", toupper(x)))
street <- function(x) {
  x <- normalize(gsub("[[:punct:]]", " ", x))
  suffix <- c(STREET="ST", AVENUE="AVE", DRIVE="DR", ROAD="RD", BOULEVARD="BLVD",
              LANE="LN", COURT="CT", CIRCLE="CIR", HIGHWAY="HWY", PARKWAY="PKWY",
              TERRACE="TER", TRAIL="TRL", PLACE="PL", COVE="CV", BUILDING="BLDG",
              APARTMENT="UNIT", APT="UNIT")
  stringi::stri_replace_all_regex(x, paste0("\\b", names(suffix), "\\b"), unname(suffix), vectorize_all=FALSE)
}
# Excel stores local wall time without a zone. Compare both sources as wall times.
folders[, day := as.IDate(INDATE, tz="UTC")]
folders[, folder := FOLDERRSN]
portal <- fread("data/raw_311/cc_folder_portal_cases.csv", colClasses="character", na.strings="")
previous <- as.data.table(readRDS("data/raw_311/austin_code_complaints_20200101_20260401.rds")$data)
fields <- names(portal)
portal <- unique(rbind(portal, previous[, ..fields]), by="case_id")
portal[, day := as.IDate(substr(opened_date,1,10))]
lookup <- fread("config/311_code_complaint_categories.csv")
for (i in seq_len(nrow(lookup))) {
  portal[grepl(lookup$description_pattern[i], description), category := lookup$complaint_category[i]]
}
stopifnot(!anyNA(portal$category))
# Require exactly one case and one workbook folder at the full address on this date.
folders[, address_key := normalize(FOLDERNAME)]
portal[, address_key := normalize(address)]
one <- function(dt) {
  dt[, n_at_key := .N, by=.(day,address_key)]
  dt[n_at_key==1 & !is.na(day) & !is.na(address_key) & nzchar(address_key), !"n_at_key"]
}
paired <- merge(one(folders[,.(day,address_key,folder)]), one(portal[,.(day,address_key,case_id,category,servicerequestnumber)]),
                by=c("day","address_key"))
folders[paired, on="folder", `:=`(case_id=i.case_id, portal_category=i.category, portal_sr=i.servicerequestnumber)]

calls <- fread("data/raw_311/cc_folder_code_requests.csv", colClasses="character", na.strings="")
stopifnot(!anyDuplicated(calls$sr_number))
calls[, time := as.POSIXct(sr_created_date, format="%Y-%m-%dT%H:%M:%S",tz="UTC")]
calls[, address_key := street(sub(",[^,]*, TX.*$", "", sr_location, ignore.case=TRUE))]
# Compare all plausible pairs before accepting unique matches in both directions.
keys <- unique(rbind(folders[,.(folder, seconds=as.numeric(INDATE), address_key=street(FOLDERNAME))],
                     folders[,.(folder, seconds=as.numeric(INDATE),
                                address_key=street(sub(" +AUSTIN( +[0-9]{5})? *$", "", ADDRESS)))]))
keys <- keys[!is.na(address_key) & nzchar(address_key)]
windows <- calls[!is.na(address_key) & nzchar(address_key),
                 .(sr_number,address_key, start=as.numeric(time), end=as.numeric(time)+900)]
# Some older intake clocks differ by one hour. Enable the shifted window only on
# dates when independent unique address/day pairs overwhelmingly exhibit that offset.
day_keys <- copy(keys)[,day:=as.IDate(as.POSIXct(seconds,origin="1970-01-01",tz="UTC"))]
anchors <- merge(one(day_keys), one(calls[,.(day=as.IDate(time),address_key,sr_number,time)]),
                 by=c("day","address_key"))
anchors <- unique(anchors,by=c("folder","sr_number"))
anchors[,lag_s:=seconds-as.numeric(time)]
offset_days <- anchors[,.(n=.N,shift_share=mean(between(lag_s,-3600,-2700))),by=day][n>=5 & shift_share>=0.80,day]
windows[, shift := as.IDate(as.POSIXct(start,origin="1970-01-01",tz="UTC")) %in% offset_days]
windows[shift==TRUE, `:=`(start=start-3600,end=end-3600)]
candidates <- unique(keys[windows,on=.(address_key,seconds>=start,seconds<=end),
                          nomatch=NULL,allow.cartesian=TRUE,.(folder,sr_number,shift)])
candidates[, by_folder:=.N,by=folder][,by_call:=.N,by=sr_number]
candidates <- candidates[by_folder==1 & by_call==1]
folders[candidates,on="folder", `:=`(time_sr=i.sr_number,clock_shift=i.shift)]
folders[, call_id := fifelse(!is.na(case_id), portal_sr, time_sr)]
# A portal number outside the selected intake types or missing is not a selected call.
folders[!call_id %chin% calls$sr_number,call_id:=NA_character_]
# Reserve known SRs for their public cases, even where the address-date join was ambiguous.
folders[is.na(case_id) & call_id %chin% na.omit(portal$servicerequestnumber),call_id:=NA_character_]
folders[, call_link := fcase(is.na(call_id), "unlinked", !is.na(case_id), "portal_sr", clock_shift==TRUE, "address_time_shifted", default="address_time")]
print(folders[,.(n=.N,linked=sum(!is.na(call_id))),by=FOLDERYEAR])
fwrite(folders[!is.na(time_sr) & !is.na(case_id),
               .(candidates=.N,agree=sum(time_sr==portal_sr,na.rm=TRUE),
                 disagree=sum(time_sr!=portal_sr,na.rm=TRUE),no_portal_sr=sum(is.na(portal_sr))),
               by=.(year=year(day),clock_shift)],folder_file("link_validation"))
# Model uses description words only. Remove numbers (identifiers, addresses, phone numbers).
# Count each word once per folder and learn the vocabulary from training documents alone.
clean <- tolower(fcoalesce(folders$FOLDERDESCRIPTION,""))
words <- strsplit(trimws(gsub("[^a-z]+"," ", clean)), " ", fixed=TRUE)
words <- lapply(words, unique)
classes <- sort(unique(portal$category))
known <- !is.na(folders$portal_category) & !is.na(folders$call_id)
fit_predict <- function(train, target) {
  train_terms <- table(unlist(words[train],use.names=FALSE))
  vocab <- names(train_terms)[train_terms>=10 & nchar(names(train_terms))>=2]
  design <- function(rows) {
    terms <- words[rows]
    term_id <- match(unlist(terms,use.names=FALSE),vocab)
    has <- !is.na(term_id)
    sparseMatrix(i=rep(seq_along(rows),lengths(terms))[has],j=term_id[has],x=1,
                 dims=c(length(rows),length(vocab)),dimnames=list(NULL,vocab))
  }
  train_x <- design(which(train))
  x <- design(target)
  model <- glmnet(train_x, factor(folders$portal_category[train],levels=classes),
                  family="multinomial",alpha=0.5,lambda=c(0.002,0.001),standardize=FALSE)
  pred <- predict(model,x,type="response",s=0.001)[,,1]
  winner <- max.col(pred,ties.method="first")
  score <- pred[cbind(seq_len(nrow(pred)),winner)]
  ok <- score>=0.80 & Matrix::rowSums(x)>=2 &
    !grepl("\\b(covid|coronavirus|pandemic|face covering)\\b",clean[target]) &
    !grepl("^\\s*(code officer|request code officer|code violation|other|unknown|n/a)[[:punct:] ]*$",clean[target])
  list(code=ifelse(ok,colnames(pred)[winner],"unresolved"),score=score)
}
# Backtest in the direction of intended use, on earlier dates.
boundary <- as.IDate("2025-01-01")
hold <- which(known & folders$day < boundary)
p <- fit_predict(known & folders$day >= boundary, hold)
validation <- data.table(day=folders$day[hold],observed=folders$portal_category[hold],predicted=p$code)
fwrite(validation[,.N,by=.(period=ifelse(day<"2023-08-01","sparse_early","dense_early"),observed,predicted)],
       folder_file("validation"))
p <- fit_predict(known, which(!is.na(folders$folder)))
folders[, category := fcoalesce(portal_category,p$code)]
folders[, label_source := fcase(!is.na(portal_category),"portal_address_date",
                                category=="unresolved","unresolved",default="text_model")]
folders[, model_score := fifelse(is.na(portal_category),round(p$score,4),NA_real_)]
fwrite(folders[,.(folder,day,case_id,call_id,call_link,portal_category,category,label_source,model_score)],
       folder_file("folders"))

# A call may have several cases. Preserve mixed categories and prioritize direct portal evidence.
pc <- portal[servicerequestnumber %chin% calls$sr_number,.(sr_number=servicerequestnumber,category,source="portal",call_link="portal_sr")]
fc <- folders[call_link %chin% c("address_time","address_time_shifted"),.(sr_number=call_id,category,source=label_source,call_link)]
evidence <- rbind(pc,fc)[,.(category=if(uniqueN(category)==1L) category[1] else "mixed",source=source[1],call_link=call_link[1]),by=sr_number]
calls[evidence,on="sr_number",`:=`(category=i.category,source=i.source,call_link=i.call_link)]
calls[is.na(category),`:=`(category="unresolved",source="no_folder_link",call_link="unlinked")]
calls[, year:=as.integer(substr(sr_created_date,1,4))]
fwrite(calls[,.(sr_number,sr_created_date,sr_type_desc,sr_location_lat,sr_location_long,category,source,call_link)],folder_file("calls"))
fwrite(calls[,.N,by=.(year,category,source)][order(year,category,source)],folder_file("annual"))
# Aggregate the recurring intake phrases as empirical examples of the City's coding.
examples <- folders[known,.(phrase=trimws(gsub("[[:space:]]+"," ",FOLDERDESCRIPTION)),portal_category)]
examples <- examples[, .N,by=.(phrase,portal_category)][,total:=sum(N),by=phrase][total>=100]
fwrite(examples[order(-total,-N)],folder_file("templates"))

# A blinded historical reading sample. Reviewers can use worksheet_row in the
# original city workbook, then compare their judgments with the folder output.
# Sampling is balanced across predicted outcomes and periods, not self-weighting.
set.seed(311)
review <- folders[,.(folder, worksheet_row=.I+1L,day,call_id,category,call_link)]
review <- review[!is.na(call_id) & call_link!="portal_sr" & day<"2023-08-01"]
review[,era:=ifelse(day<"2020-01-01","2016_2019","2020_2023")]
review <- review[, .SD[sample.int(.N,min(.N,25L))],by=.(era,category)]
review <- review[sample.int(nrow(review)),.(folder,worksheet_row,day,call_id,reviewer_category="",reviewer_notes="")]
fwrite(review,folder_file("blinded_review"))
