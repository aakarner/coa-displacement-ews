source("scripts/reviews/landlord_portfolios/cosine.R")
s <- c("", "A", "AAAAB", "AAAAB", "ZZZXY", "AUS 123456", "AUS 123457",
       "Él árbol", "El arbol", "ABCDE", "ABCDF", "ABABA", "ABCDE BCD")
pairs <- expand.grid(a = seq_along(s), b = seq_along(s))
# Independent frequency tables for each pair, including a 3/4 boundary.
grams <- function(z) {
  b <- as.integer(charToRaw(enc2utf8(z)))
  table(256L * head(b, -1L) + tail(b, -1L))
}
expected <- mapply(function(x,y) {
  a <- grams(s[x])
  b <- grams(s[y])
  common <- intersect(names(a),names(b))
  sum(a[common] * b[common]) > .75 * sqrt(sum(a*a)) * sqrt(sum(b*b))
}, pairs$a, pairs$b)
stopifnot(identical(similar_bigrams(s, pairs$a, pairs$b), expected),
  !similar_bigrams(s,10L,11L), !length(similar_bigrams(character(),integer(),integer())))
cat("Cosine decisions match direct byte counts including duplicates, UTF-8 and the strict threshold.\n")
