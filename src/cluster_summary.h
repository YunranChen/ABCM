#ifndef ABCM_CLUSTER_SUMMARY_H
#define ABCM_CLUSTER_SUMMARY_H

#include <RcppArmadillo.h>
#include <vector>

// Cluster summary structure
struct ClusterSummary {
    int size;
    arma::vec eta0;    // J-dimensional vector (first row of Q^T * y)
    double etaSS;      // within-cluster sum of squares
    arma::uvec members; // indices of units in this cluster (0-based)
};

// Hyperparameter structure
struct Hyperparams {
    double df_extra;
    double a;
    double b;
    double c;
    double lam_shape;
};

// Compute cluster summary for a submatrix of data
ClusterSummary get_clustsummary_cpp(const arma::mat& y);

// Compute all cluster summaries
std::vector<ClusterSummary> compute_all_summaries(
    const arma::mat& data, const arma::ivec& labels, int nclust);

// Extract sizes from vector of summaries
arma::ivec get_csizes(const std::vector<ClusterSummary>& summaries);

// Extract eta0 matrix (J x k) from vector of summaries
arma::mat get_eta0_mat(const std::vector<ClusterSummary>& summaries);

// Extract etaSS vector from vector of summaries
arma::vec get_etaSS_vec(const std::vector<ClusterSummary>& summaries);

// Build A0 matrix from hyperparams and cluster sizes
arma::mat build_A0(const arma::ivec& csizes, const Hyperparams& hg);

#endif // ABCM_CLUSTER_SUMMARY_H
