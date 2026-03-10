#include "marginal_likelihood.h"
#include <cmath>

// [[Rcpp::depends(RcppArmadillo)]]

double log_marglike_Fn_cpp(const std::vector<ClusterSummary>& summaries,
                           const Hyperparams& hg) {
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
    double A_lams = hg.lam_shape * hg.a;

    double term0 = -(double)n * J / 2.0 * std::log(M_PI);
    double term1 = 0.5 * nu * logdet_cpp(A0) -
                   0.5 * (nu + J) * logdet_cpp(A0 + eta0.t() * eta0);
    double term2 = lmvgamma_cpp((nu + J) / 2.0, k) - lmvgamma_cpp(nu / 2.0, k);

    double term3 = 0.0;
    double term4 = 0.0;
    for (int i = 0; i < k; i++) {
        if (csizes(i) > 1) {
            double nl = nu_lams(i);
            double al = A_lams;
            double es = etaSS(i);
            int cs = csizes(i);
            term3 += 0.5 * (nl * std::log(al) -
                           (nl + J * (cs - 1.0)) * std::log(al + es));
            term4 += R::lgammafn((nl + J * (cs - 1.0)) / 2.0) -
                     R::lgammafn(nl / 2.0);
        }
    }
    return term0 + term1 + term2 + term3 + term4;
}

arma::vec log_marglike_add_Fn_cpp(
    const arma::ivec& clust_labels,
    const std::vector<ClusterSummary>& summaries,
    const arma::mat& data,
    int unit, // 0-based index
    const arma::ivec& try_labels_in, // 1-based labels to try (empty = all)
    bool try_new,
    const Hyperparams& hg) {

    // Extract current summaries
    arma::ivec csizes = get_csizes(summaries);
    arma::mat eta0 = get_eta0_mat(summaries);
    arma::vec etaSS = get_etaSS_vec(summaries);

    int J = eta0.n_rows;
    int n = arma::accu(csizes) + 1; // adding one unit
    int k = csizes.n_elem;

    double nu = k + 1.0 + hg.df_extra;
    arma::mat A0 = build_A0(csizes, hg);
    arma::vec nu_lams(k);
    nu_lams.fill(hg.lam_shape + 2.0);
    double A_lams_val = hg.lam_shape * hg.a;

    double term0 = -(double)n * J / 2.0 * std::log(M_PI);
    double term2 = lmvgamma_cpp((nu + J) / 2.0, k) - lmvgamma_cpp(nu / 2.0, k);

    // Determine which labels to try
    arma::ivec try_labels;
    if (try_labels_in.n_elem == 0) {
        try_labels = arma::regspace<arma::ivec>(1, k);
    } else {
        try_labels = try_labels_in;
    }
    int n_try = try_labels.n_elem;
    int n_out = n_try + (try_new ? 1 : 0);
    arma::vec out(n_out);

    // For each candidate existing label
    for (int idx = 0; idx < n_try; idx++) {
        int lab = try_labels(idx); // 1-based

        // Make local copies
        arma::ivec local_csizes = csizes;
        arma::mat local_eta0 = eta0;
        arma::vec local_etaSS = etaSS;

        // Temporarily add unit to cluster lab
        // Find all units in cluster lab + the new unit
        arma::ivec temp_labels = clust_labels;
        temp_labels(unit) = lab;

        std::vector<arma::uword> members_idx;
        for (arma::uword i = 0; i < (arma::uword)temp_labels.n_elem; i++) {
            if (temp_labels(i) == lab) members_idx.push_back(i);
        }
        arma::uvec members = arma::conv_to<arma::uvec>::from(members_idx);
        arma::mat subdata = data.rows(members);
        ClusterSummary cs = get_clustsummary_cpp(subdata);

        local_csizes(lab - 1) = cs.size;
        local_eta0.col(lab - 1) = cs.eta0;
        local_etaSS(lab - 1) = cs.etaSS;

        // Compute marginal likelihood with updated summaries
        // Note: A0 is NOT rebuilt (uses original csizes, matches R code)
        double term1 = 0.5 * nu * logdet_cpp(A0) -
                       0.5 * (nu + J) * logdet_cpp(A0 + local_eta0.t() * local_eta0);
        double term3 = 0.0;
        double term4 = 0.0;
        for (int i = 0; i < k; i++) {
            if (local_csizes(i) > 1) {
                double nl = nu_lams(i);
                double al = A_lams_val;
                double es = local_etaSS(i);
                int cs_i = local_csizes(i);
                term3 += 0.5 * (nl * std::log(al) -
                               (nl + J * (cs_i - 1.0)) * std::log(al + es));
                term4 += R::lgammafn((nl + J * (cs_i - 1.0)) / 2.0) -
                         R::lgammafn(nl / 2.0);
            }
        }
        out(idx) = term0 + term1 + term2 + term3 + term4;
    }

    // New cluster case
    if (try_new) {
        int new_k = k + 1;
        arma::ivec new_csizes(new_k);
        new_csizes.head(k) = csizes;
        new_csizes(k) = 1;

        arma::mat new_eta0(J, new_k);
        new_eta0.head_cols(k) = eta0;
        // Singleton: eta0 = data[unit,]
        ClusterSummary cs_new = get_clustsummary_cpp(data.row(unit));
        new_eta0.col(k) = cs_new.eta0;

        arma::vec new_etaSS(new_k);
        new_etaSS.head(k) = etaSS;
        new_etaSS(k) = 0.0;

        double new_nu = new_k + 1.0 + hg.df_extra;
        arma::mat new_A0 = build_A0(new_csizes, hg);
        arma::vec new_nu_lams(new_k);
        new_nu_lams.fill(hg.lam_shape + 2.0);
        double new_A_lams = hg.lam_shape * hg.a;

        double new_term0 = -(double)n * J / 2.0 * std::log(M_PI);
        double new_term1 = 0.5 * new_nu * logdet_cpp(new_A0) -
                           0.5 * (new_nu + J) * logdet_cpp(new_A0 + new_eta0.t() * new_eta0);
        double new_term2 = lmvgamma_cpp((new_nu + J) / 2.0, new_k) -
                           lmvgamma_cpp(new_nu / 2.0, new_k);
        double new_term3 = 0.0;
        double new_term4 = 0.0;
        for (int i = 0; i < new_k; i++) {
            if (new_csizes(i) > 1) {
                double nl = new_nu_lams(i);
                double al = new_A_lams;
                double es = new_etaSS(i);
                int cs_i = new_csizes(i);
                new_term3 += 0.5 * (nl * std::log(al) -
                                   (nl + J * (cs_i - 1.0)) * std::log(al + es));
                new_term4 += R::lgammafn((nl + J * (cs_i - 1.0)) / 2.0) -
                             R::lgammafn(nl / 2.0);
            }
        }
        out(n_try) = new_term0 + new_term1 + new_term2 + new_term3 + new_term4;
    }

    return out;
}

// R-callable wrapper for testing
// [[Rcpp::export]]
double log_marglike_Fn_cpp_r(Rcpp::List summaries_list, Rcpp::List hyperg_list) {
    int k = summaries_list.size();
    std::vector<ClusterSummary> summaries(k);
    for (int i = 0; i < k; i++) {
        Rcpp::List s = summaries_list[i];
        summaries[i].size = Rcpp::as<int>(s["size"]);
        summaries[i].eta0 = Rcpp::as<arma::vec>(s["eta0"]);
        summaries[i].etaSS = Rcpp::as<double>(s["etaSS"]);
        if (s.containsElementNamed("members")) {
            arma::ivec mem = Rcpp::as<arma::ivec>(s["members"]);
            summaries[i].members = arma::conv_to<arma::uvec>::from(mem - 1); // 1-based to 0-based
        }
    }
    Hyperparams hg;
    hg.df_extra = Rcpp::as<double>(hyperg_list["df_extra"]);
    hg.a = Rcpp::as<double>(hyperg_list["a"]);
    hg.b = Rcpp::as<double>(hyperg_list["b"]);
    hg.c = Rcpp::as<double>(hyperg_list["c"]);
    hg.lam_shape = Rcpp::as<double>(hyperg_list["lam_shape"]);
    return log_marglike_Fn_cpp(summaries, hg);
}

// [[Rcpp::export]]
arma::vec log_marglike_add_Fn_cpp_r(
    const arma::ivec& clust_labels, // 1-based
    Rcpp::List summaries_list,
    const arma::mat& data,
    int unit, // 1-based
    Rcpp::Nullable<arma::ivec> try_labels_in = R_NilValue,
    bool try_new = true,
    Rcpp::Nullable<Rcpp::List> hyperg_list_in = R_NilValue) {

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

    Rcpp::List hl = Rcpp::as<Rcpp::List>(hyperg_list_in);
    Hyperparams hg;
    hg.df_extra = Rcpp::as<double>(hl["df_extra"]);
    hg.a = Rcpp::as<double>(hl["a"]);
    hg.b = Rcpp::as<double>(hl["b"]);
    hg.c = Rcpp::as<double>(hl["c"]);
    hg.lam_shape = Rcpp::as<double>(hl["lam_shape"]);

    // Convert 1-based labels to 1-based (R convention kept for labels)
    arma::ivec try_labels;
    if (try_labels_in.isNotNull()) {
        try_labels = Rcpp::as<arma::ivec>(try_labels_in);
    }

    return log_marglike_add_Fn_cpp(clust_labels, summaries, data,
                                    unit - 1, // convert to 0-based
                                    try_labels, try_new, hg);
}
