# Byte bigrams, with one column per unique site fingerprint. Sparse operations
# keep the same strict cosine threshold without requiring a local C++ compiler.
similar_bigrams <- function(strings, from, to) {
  stopifnot(length(from) == length(to), !anyNA(strings), !anyNA(from), !anyNA(to))
  if (!length(from)) return(logical())
  grams <- lapply(enc2utf8(strings), function(s) {
    b <- as.integer(charToRaw(s))
    n <- length(b)
    if (n < 2L) return(integer())
    1L + 256L * b[-n] + b[-1L]
  })
  m <- Matrix::sparseMatrix(i = as.integer(unlist(grams, use.names = FALSE)),
    j = rep.int(seq_along(strings), lengths(grams)), x = rep(1, sum(lengths(grams))),
    dims = c(65536L, length(strings)))
  norms <- sqrt(Matrix::colSums(m * m))
  result <- logical(length(from))
  for (start in seq.int(1L, length(from), by = 25000L)) {
    i <- start:min(start + 24999L, length(from))
    a <- from[i]
    b <- to[i]
    dot <- Matrix::colSums(m[,a,drop=FALSE] * m[,b,drop=FALSE])
    result[i] <- dot > 0.75 * norms[a] * norms[b]
  }
  result
}
