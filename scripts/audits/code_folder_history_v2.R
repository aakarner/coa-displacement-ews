# Run from the repository root. Preserve the original 311 universe and count each request once.
suppressPackageStartupMessages(library(data.table))

cases <- fread("data/CC_Folders_2016_2026_v2.csv", colClasses = "character",
               select = c("FOLDERRSN", "SERVICEREQUESTNUMBER", "FOLDERDESCRIPTION",
                          "REPORTEDBY", "REPEATOFFENDERRELATED"))
calls <- fread("data/raw_311/cc_folder_code_requests.csv", colClasses = "character",
               select = c("sr_number", "sr_created_date", "sr_type_desc",
                          "sr_location_lat", "sr_location_long"))
stopifnot(!anyDuplicated(cases$FOLDERRSN), !anyDuplicated(calls$sr_number))
cases[, sr_number := trimws(SERVICEREQUESTNUMBER)]
cases[, description := trimws(FOLDERDESCRIPTION)]
categories <- fread("config/311_code_complaint_categories.csv")
cases[, category := fcase(description == "SWS Chp 15 Violation(s)", "sws_chapter_15",
                          is.na(description) | description %chin% c("", "Unknown"), "unknown",
                          default = NA_character_)]
for (i in seq_len(nrow(categories))) {
  cases[grepl(categories$description_pattern[i], description),
        category := categories$complaint_category[i]]
}
stopifnot(!anyNA(cases$category))

cases[, investigator := tolower(trimws(REPORTEDBY)) == "investigator"]
cases[is.na(REPORTEDBY) | trimws(REPORTEDBY) == "", investigator := NA]
cases[, program := trimws(REPEATOFFENDERRELATED)]
stopifnot(all(na.omit(cases$program) %chin% c("", "Yes", "No")))
# An affirmative value on any linked folder establishes presence. All folders
# must explicitly indicate absence before a request can be marked negative.
classified <- cases[sr_number %chin% calls$sr_number, .(
  folder_count = .N,
  category = if (uniqueN(category) == 1L) category[1L] else "mixed",
  investigator_reported = any(investigator),
  repeat_offender_related = any(fifelse(program == "", NA, program == "Yes"))
), by = sr_number]

result <- classified[calls, on = "sr_number"]
result[is.na(folder_count), `:=`(folder_count = 0L, category = "unlinked")]
setcolorder(result, c(names(calls), names(classified)[-1L]))
stopifnot(nrow(result) == nrow(calls), !anyDuplicated(result$sr_number))
fwrite(result, "output/311_code_history_v2_calls.csv", na = "")
