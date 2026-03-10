#ifndef ABCM_POSTERIOR_H
#define ABCM_POSTERIOR_H

#include "cluster_summary.h"
#include "math_utils.h"
#include "marginal_likelihood.h"

// Result of logpostFn computation
struct PostResult {
    double logpost;
    arma::mat Sigma;
    arma::mat Sigma_rb; // Rao-Blackwellized
};

// Compute log posterior, optionally sample Sigma
PostResult logpostFn_cpp(
    const std::vector<ClusterSummary>& summaries,
    double GAMMA,
    bool MFM,
    const arma::vec& logVterms,
    bool getSigma,
    const Hyperparams& hg);

// Sample from inverse-Wishart via Bartlett decomposition
// Returns a draw from InvWishart(df, scale)
arma::mat rInvWishart_cpp(int df, const arma::mat& scale);

// Construct Q D Q^T and reorder to original unit ordering
arma::mat construct_Sigma(const arma::mat& A, const arma::vec& lambda,
                          const arma::ivec& csizes,
                          const std::vector<ClusterSummary>& summaries);

#endif // ABCM_POSTERIOR_H
