#include "posterior.h"
#include <cmath>

// [[Rcpp::depends(RcppArmadillo)]]

// Inverse-Wishart via Bartlett decomposition
// InvWishart(df, scale) = solve(Wishart(df, inv(scale)))
arma::mat rInvWishart_cpp(int df, const arma::mat& scale) {
    int p = scale.n_rows;
    arma::mat scale_inv = arma::inv_sympd(scale);

    // Bartlett decomposition: T is lower triangular
    arma::mat T(p, p, arma::fill::zeros);
    for (int i = 0; i < p; i++) {
        T(i, i) = std::sqrt(R::rchisq(df - i));
        for (int j = 0; j < i; j++) {
            T(i, j) = R::rnorm(0.0, 1.0);
        }
    }

    // W = L * T * T' * L'  where scale_inv = L * L'
    arma::mat L = arma::chol(scale_inv, "lower");
    arma::mat LT = L * T;
    arma::mat W = LT * LT.t();
    // InvWishart draw = inv(W)
    return arma::inv_sympd(W);
}

arma::mat construct_Sigma(const arma::mat& A, const arma::vec& lambda,
                          const arma::ivec& csizes,
                          const std::vector<ClusterSummary>& summaries) {
    int k = csizes.n_elem;
    int n = arma::accu(csizes);

    // Build block-diagonal D matrix (n x n)
    // D = bdiag(A, lambda[1]*I_{cs1-1}, lambda[2]*I_{cs2-1}, ..., lambda[k]*I_{csk-1})
    arma::mat D(n, n, arma::fill::zeros);
    // Top-left k x k block is A
    D.submat(0, 0, k - 1, k - 1) = A;
    // Remaining blocks
    int pos = k;
    for (int j = 0; j < k; j++) {
        int block_size = csizes(j) - 1;
        if (block_size > 0) {
            for (int ii = 0; ii < block_size; ii++) {
                D(pos + ii, pos + ii) = lambda(j);
            }
            pos += block_size;
        }
    }

    // Build Q matrix: block-diagonal of Qmat(cs1), ..., Qmat(csk)
    // Then rearrange columns: first entries (column 1 of each block) come first,
    // then the rest
    arma::mat Q(n, n, arma::fill::zeros);
    int row_pos = 0;
    arma::uvec first_entries(k);
    int col_offset = 0;
    for (int j = 0; j < k; j++) {
        arma::mat Qj = Qmat_cpp(csizes(j));
        Q.submat(row_pos, col_offset, row_pos + csizes(j) - 1, col_offset + csizes(j) - 1) = Qj;
        first_entries(j) = col_offset;
        row_pos += csizes(j);
        col_offset += csizes(j);
    }

    // Rearrange columns: first_entries columns first, then the rest
    arma::uvec all_cols = arma::regspace<arma::uvec>(0, n - 1);
    arma::uvec rest_cols;
    {
        std::vector<arma::uword> rest;
        for (int i = 0; i < n; i++) {
            bool is_first = false;
            for (int j = 0; j < k; j++) {
                if ((arma::uword)i == first_entries(j)) { is_first = true; break; }
            }
            if (!is_first) rest.push_back(i);
        }
        rest_cols = arma::conv_to<arma::uvec>::from(rest);
    }
    arma::uvec col_order = arma::join_cols(first_entries, rest_cols);
    arma::mat Q_reordered = Q.cols(col_order);

    // Sigma = Q * D * Q'
    arma::mat SIG = Q_reordered * D * Q_reordered.t();

    // Reorder rows and columns to match original unit ordering
    // member.pos = concatenation of all cluster members (0-based)
    arma::uvec member_pos(n);
    int mp = 0;
    for (int j = 0; j < k; j++) {
        for (arma::uword m = 0; m < summaries[j].members.n_elem; m++) {
            member_pos(mp++) = summaries[j].members(m);
        }
    }
    // reverse.pos = order(member_pos) — gives the permutation to restore original ordering
    arma::uvec reverse_pos = arma::sort_index(member_pos);

    arma::mat Sigma(n, n);
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            Sigma(i, j) = SIG(reverse_pos(i), reverse_pos(j));
        }
    }
    return Sigma;
}

PostResult logpostFn_cpp(
    const std::vector<ClusterSummary>& summaries,
    double GAMMA,
    bool MFM,
    const arma::vec& logVterms,
    bool getSigma,
    const Hyperparams& hg) {

    PostResult result;
    arma::ivec csizes = get_csizes(summaries);
    arma::mat eta0 = get_eta0_mat(summaries);
    arma::vec etaSS = get_etaSS_vec(summaries);

    int J = eta0.n_rows;
    int n = arma::accu(csizes);
    int k = csizes.n_elem;

    double nu = k + 1.0 + hg.df_extra;
    arma::mat A0 = build_A0(csizes, hg);
    arma::vec nu_lams(k);
    nu_lams.fill(hg.lam_shape + 2.0);
    double A_lams_val = hg.lam_shape * hg.a;

    // Compute log likelihood (same as log_marglike_Fn_cpp)
    double term0 = -(double)n * J / 2.0 * std::log(M_PI);
    arma::mat eta0_cross = eta0.t() * eta0; // k x k
    double term1 = 0.5 * nu * logdet_cpp(A0) -
                   0.5 * (nu + J) * logdet_cpp(A0 + eta0_cross);
    double term2 = lmvgamma_cpp((nu + J) / 2.0, k) - lmvgamma_cpp(nu / 2.0, k);

    double term3 = 0.0;
    double term4 = 0.0;
    for (int i = 0; i < k; i++) {
        if (csizes(i) > 1) {
            double nl = nu_lams(i);
            double al = A_lams_val;
            double es = etaSS(i);
            int cs = csizes(i);
            term3 += 0.5 * (nl * std::log(al) -
                           (nl + J * (cs - 1.0)) * std::log(al + es));
            term4 += R::lgammafn((nl + J * (cs - 1.0)) / 2.0) -
                     R::lgammafn(nl / 2.0);
        }
    }
    double loglik = term0 + term1 + term2 + term3 + term4;

    // Sample Sigma if requested
    if (getSigma) {
        arma::mat A1 = A0 + eta0_cross;
        A1.diag() *= (1.0 + 1e-10);

        // Rao-Blackwellized estimate
        arma::mat A_rb = A1 / (nu + J - k - 1.0);
        arma::vec lambda_rb(k);
        for (int i = 0; i < k; i++) {
            lambda_rb(i) = (A_lams_val + etaSS(i)) /
                           (nu_lams(i) + (csizes(i) - 1.0) * J - 2.0);
        }

        // Random draw
        arma::mat A_draw = rInvWishart_cpp(nu + J, A1);
        arma::vec lambda_draw(k);
        for (int i = 0; i < k; i++) {
            double shape = (nu_lams(i) + (csizes(i) - 1.0) * J) / 2.0;
            double rate = (A_lams_val + etaSS(i)) / 2.0;
            lambda_draw(i) = 1.0 / R::rgamma(shape, 1.0 / rate);
        }

        result.Sigma = construct_Sigma(A_draw, lambda_draw, csizes, summaries);
        result.Sigma_rb = construct_Sigma(A_rb, lambda_rb, csizes, summaries);
    } else {
        result.Sigma = arma::mat();
        result.Sigma_rb = arma::mat();
    }

    // Compute log posterior (prior term)
    if (MFM) {
        double prior_sum = 0.0;
        for (int i = 0; i < k; i++) {
            prior_sum += x_sup_m_scalar(GAMMA, csizes(i), true);
        }
        result.logpost = loglik + logVterms(k - 1) + prior_sum; // logVterms is 0-indexed, k-1
    } else {
        double prior_sum = k * std::log(GAMMA);
        for (int i = 0; i < k; i++) {
            prior_sum += R::lgammafn(csizes(i));
        }
        double denom = 0.0;
        for (int i = 1; i <= n; i++) {
            denom += std::log(GAMMA + i - 1.0);
        }
        result.logpost = loglik + prior_sum - denom;
    }

    return result;
}

// ============================================================
// R-callable wrappers for testing
// ============================================================

// Helper to convert R list of summaries to C++ vector
static std::vector<ClusterSummary> list_to_summaries(Rcpp::List summaries_list) {
    int k = summaries_list.size();
    std::vector<ClusterSummary> summaries(k);
    for (int i = 0; i < k; i++) {
        Rcpp::List s = summaries_list[i];
        summaries[i].size = Rcpp::as<int>(s["size"]);
        summaries[i].eta0 = Rcpp::as<arma::vec>(s["eta0"]);
        summaries[i].etaSS = Rcpp::as<double>(s["etaSS"]);
        if (s.containsElementNamed("members")) {
            arma::ivec mem = Rcpp::as<arma::ivec>(s["members"]);
            summaries[i].members = arma::conv_to<arma::uvec>::from(mem - 1);
        }
    }
    return summaries;
}

// [[Rcpp::export]]
Rcpp::List logpostFn_cpp_r(Rcpp::List summaries_list,
                           double GAMMA, bool MFM,
                           const arma::vec& logVterms,
                           bool getSigma,
                           Rcpp::List hyperg_list) {
    std::vector<ClusterSummary> summaries = list_to_summaries(summaries_list);
    Hyperparams hg;
    hg.df_extra = Rcpp::as<double>(hyperg_list["df_extra"]);
    hg.a = Rcpp::as<double>(hyperg_list["a"]);
    hg.b = Rcpp::as<double>(hyperg_list["b"]);
    hg.c = Rcpp::as<double>(hyperg_list["c"]);
    hg.lam_shape = Rcpp::as<double>(hyperg_list["lam_shape"]);

    PostResult res = logpostFn_cpp(summaries, GAMMA, MFM, logVterms, getSigma, hg);
    return Rcpp::List::create(
        Rcpp::Named("logpost") = res.logpost,
        Rcpp::Named("Sigma") = res.Sigma,
        Rcpp::Named("Sigma.rb") = res.Sigma_rb
    );
}

// [[Rcpp::export]]
arma::mat construct_Sigma_cpp_r(const arma::mat& A, const arma::vec& lambda,
                                const arma::ivec& csizes,
                                Rcpp::List summaries_list) {
    std::vector<ClusterSummary> summaries = list_to_summaries(summaries_list);
    return construct_Sigma(A, lambda, csizes, summaries);
}

// [[Rcpp::export]]
arma::mat rInvWishart_cpp_r(int df, const arma::mat& scale) {
    return rInvWishart_cpp(df, scale);
}
