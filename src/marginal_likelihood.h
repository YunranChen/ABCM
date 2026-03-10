#ifndef ABCM_MARGINAL_LIKELIHOOD_H
#define ABCM_MARGINAL_LIKELIHOOD_H

#include "cluster_summary.h"
#include "math_utils.h"

// Full log marginal likelihood given all cluster summaries
double log_marglike_Fn_cpp(const std::vector<ClusterSummary>& summaries,
                           const Hyperparams& hg);

// Incremental log marginal likelihood for adding one unit to each candidate cluster
// Returns vector of length (nclust + try_new) 
// If try_labels is empty, tries all existing labels 1:nclust
// If try_new is true, appends the "new cluster" case
arma::vec log_marglike_add_Fn_cpp(
    const arma::ivec& clust_labels,
    const std::vector<ClusterSummary>& summaries,
    const arma::mat& data,
    int unit, // 0-based index
    const arma::ivec& try_labels, // 1-based labels to try (empty = all)
    bool try_new,
    const Hyperparams& hg);

#endif // ABCM_MARGINAL_LIKELIHOOD_H
