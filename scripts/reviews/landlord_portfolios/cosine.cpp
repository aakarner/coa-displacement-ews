#include <Rcpp.h>
#include <map>
#include <cmath>

// Compute upstream's byte-bigram cosine test only for pairs already sharing
// exact evidence. Fuzzy similarity alone contributes one point and cannot link.
 // [[Rcpp::export]]
Rcpp::LogicalVector similar_bigrams(Rcpp::CharacterVector strings,
                                    Rcpp::IntegerVector from, Rcpp::IntegerVector to) {
  std::vector<std::map<unsigned, double>> counts(strings.size());
  std::vector<double> norms(strings.size());
  for (int i = 0; i < strings.size(); ++i) {
    std::string s = Rcpp::as<std::string>(strings[i]);
    for (size_t j = 1; j < s.size(); ++j)
      ++counts[i][256u * static_cast<unsigned char>(s[j - 1]) + static_cast<unsigned char>(s[j])];
    for (const auto& kv : counts[i]) norms[i] += kv.second * kv.second;
    norms[i] = std::sqrt(norms[i]);
  }
  Rcpp::LogicalVector result(from.size());
  for (int k = 0; k < from.size(); ++k) {
    int a = from[k] - 1, b = to[k] - 1;
    double dot = 0;
    for (const auto& kv : counts[a]) {
      auto it = counts[b].find(kv.first);
      if (it != counts[b].end()) dot += kv.second * it->second;
    }
    result[k] = dot > 0.75 * norms[a] * norms[b];
  }
  return result;
}
