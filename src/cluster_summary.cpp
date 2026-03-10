#include "cluster_summary.h"
#include <cmath>

// [[Rcpp::depends(RcppArmadillo)]]

ClusterSummary get_clustsummary_cpp(const arma::mat& y) {
    ClusterSummary cs;
    int n = y.n_rows;
    int J = y.n_cols;
    cs.size = n;

    if (n == 1) {
        cs.eta0 = y.row(0).t();
        cs.etaSS = 0.0;
    } else {
        // Cumulative sum along rows
        arma::mat sy(n, J);
        sy.row(0) = y.row(0);
        for (int i = 1; i < n; i++) {
            sy.row(i) = sy.row(i - 1) + y.row(i);
        }
        // eta0 = sy[n,:] / sqrt(n)
        cs.eta0 = sy.row(n - 1).t() / std::sqrt((double)n);

        // ty = outer(rep(1,n-1), y[n,]) + sy[-n,] - (2:n)*y[-n,]
        // etaSS = sum(ty^2 / (j + j^2)) for j = 1..(n-1)
        cs.etaSS = 0.0;
        for (int j = 0; j < n - 1; j++) {
            double jj = j + 1.0; // R's 1:(n-1)
            double norm = jj + jj * jj;
            for (int col = 0; col < J; col++) {
                double val = y(n - 1, col) + sy(j, col) - (jj + 1.0) * y(j, col);
                cs.etaSS += val * val / norm;
            }
        }
    }
    return cs;
}

std::vector<ClusterSummary> compute_all_summaries(
    const arma::mat& data, const arma::ivec& labels, int nclust) {

    std::vector<ClusterSummary> summaries(nclust);
    for (int lab = 0; lab < nclust; lab++) {
        // Find members (labels are 1-based)
        arma::uvec members;
        {
            std::vector<arma::uword> idx;
            for (arma::uword i = 0; i < (arma::uword)labels.n_elem; i++) {
                if (labels(i) == lab + 1) idx.push_back(i);
            }
            members = arma::conv_to<arma::uvec>::from(idx);
        }
        arma::mat subdata = data.rows(members);
        summaries[lab] = get_clustsummary_cpp(subdata);
        summaries[lab].members = members; // 0-based indices
    }
    return summaries;
}

arma::ivec get_csizes(const std::vector<ClusterSummary>& summaries) {
    int k = summaries.size();
    arma::ivec csizes(k);
    for (int i = 0; i < k; i++) csizes(i) = summaries[i].size;
    return csizes;
}

arma::mat get_eta0_mat(const std::vector<ClusterSummary>& summaries) {
    if (summaries.empty()) return arma::mat();
    int J = summaries[0].eta0.n_elem;
    int k = summaries.size();
    arma::mat eta0(J, k);
    for (int i = 0; i < k; i++) {
        eta0.col(i) = summaries[i].eta0;
    }
    return eta0;
}

arma::vec get_etaSS_vec(const std::vector<ClusterSummary>& summaries) {
    int k = summaries.size();
    arma::vec etaSS(k);
    for (int i = 0; i < k; i++) etaSS(i) = summaries[i].etaSS;
    return etaSS;
}

arma::mat build_A0(const arma::ivec& csizes, const Hyperparams& hg) {
    int k = csizes.n_elem;
    arma::vec sqrt_cs(k);
    for (int i = 0; i < k; i++) sqrt_cs(i) = std::sqrt((double)csizes(i));

    arma::mat A0 = hg.df_extra * (hg.b * sqrt_cs * sqrt_cs.t());
    for (int i = 0; i < k; i++) {
        A0(i, i) += hg.df_extra * (csizes(i) * hg.c + hg.a);
    }
    return A0;
}

// R-callable test wrappers
// [[Rcpp::export]]
Rcpp::List get_clustsummary_cpp_r(const arma::mat& y) {
    ClusterSummary cs = get_clustsummary_cpp(y);
    return Rcpp::List::create(
        Rcpp::Named("size") = cs.size,
        Rcpp::Named("eta0") = cs.eta0,
        Rcpp::Named("etaSS") = cs.etaSS
    );
}
