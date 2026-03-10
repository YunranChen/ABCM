#include "posterior.h"
#include "optim_bfgs.h"
#include <algorithm>
#include <numeric>

// [[Rcpp::depends(RcppArmadillo)]]

// ============================================================================
// Helper: weighted pair selection (replaces get.node.pair)
// ============================================================================
static std::pair<int,int> get_node_pair_cpp(const arma::mat& p_pair) {
    int n = p_pair.n_rows;
    arma::vec row_sums = arma::sum(p_pair, 1);
    double tot = arma::accu(row_sums);

    if (tot == 0.0) {
        // Uniform random pair
        int i = (int)(R::runif(0, n));
        if (i >= n) i = n - 1;
        int j = i;
        while (j == i) {
            j = (int)(R::runif(0, n));
            if (j >= n) j = n - 1;
        }
        return {i, j};
    }

    // Sample i proportional to row sums
    arma::vec cum = arma::cumsum(row_sums) / arma::accu(row_sums);
    double u1 = R::runif(0, 1);
    int i = 0;
    while (i < n - 1 && cum(i) < u1) i++;

    // Sample j proportional to p_pair[i,]
    arma::vec pi_row = p_pair.row(i).t();
    double row_tot = arma::accu(pi_row);
    if (row_tot == 0.0) {
        int j = (int)(R::runif(0, n));
        if (j >= n) j = n - 1;
        return {i, j};
    }
    arma::vec cum2 = arma::cumsum(pi_row) / row_tot;
    double u2 = R::runif(0, 1);
    int j = 0;
    while (j < n - 1 && cum2(j) < u2) j++;

    return {i, j};
}

// ============================================================================
// Helper: categorical sample from log-probabilities
// ============================================================================
static int sample_categorical(const arma::vec& log_probs) {
    arma::vec probs = arma::exp(log_probs - log_probs.max());
    double total = arma::accu(probs);
    probs /= total;
    double u = R::runif(0, 1);
    double cum = 0.0;
    for (arma::uword i = 0; i < probs.n_elem; i++) {
        cum += probs(i);
        if (u <= cum) return (int)i;
    }
    return (int)(probs.n_elem - 1);
}

// ============================================================================
// Helper: random permutation of integers using R's RNG
// ============================================================================
static arma::uvec random_permutation(int n) {
    arma::uvec perm(n);
    for (int i = 0; i < n; i++) perm(i) = i;
    // Fisher-Yates shuffle using R's RNG
    for (int i = n - 1; i > 0; i--) {
        int j = (int)(R::runif(0, i + 1));
        if (j > i) j = i;
        std::swap(perm(i), perm(j));
    }
    return perm;
}

// ============================================================================
// Helper: sample k from n without replacement
// ============================================================================
static arma::uvec sample_without_replacement(int n, int k) {
    if (k >= n) {
        return random_permutation(n);
    }
    // Reservoir-like sampling using R's RNG
    arma::uvec result(k);
    arma::uvec pool(n);
    for (int i = 0; i < n; i++) pool(i) = i;
    for (int i = 0; i < k; i++) {
        int j = i + (int)(R::runif(0, n - i));
        if (j >= n) j = n - 1;
        std::swap(pool(i), pool(j));
        result(i) = pool(i);
    }
    return result;
}

// ============================================================================
// Helper: find indices where labels == val
// ============================================================================
static arma::uvec which_equal(const arma::ivec& labels, int val) {
    std::vector<arma::uword> idx;
    for (arma::uword i = 0; i < (arma::uword)labels.n_elem; i++) {
        if (labels(i) == val) idx.push_back(i);
    }
    return arma::conv_to<arma::uvec>::from(idx);
}

// ============================================================================
// Helper: relabel to contiguous 1:k
// ============================================================================
static void relabel_contiguous(arma::ivec& labels) {
    arma::ivec unique_labs = arma::unique(labels);
    unique_labs = arma::sort(unique_labs);
    // Only relabel positive labels
    std::vector<int> pos_labs;
    for (arma::uword i = 0; i < unique_labs.n_elem; i++) {
        if (unique_labs(i) > 0) pos_labs.push_back(unique_labs(i));
    }
    std::map<int, int> label_map;
    for (int i = 0; i < (int)pos_labs.size(); i++) {
        label_map[pos_labs[i]] = i + 1;
    }
    for (arma::uword i = 0; i < (arma::uword)labels.n_elem; i++) {
        if (labels(i) > 0) {
            labels(i) = label_map[labels(i)];
        }
    }
}

// ============================================================================
// Helper: log prior on hyperparameters (transformed space)
// ============================================================================
static double logprior_fn(const arma::vec& par) {
    return R::dgamma(std::exp(par(0)), 2.0, 1.0/4.0, 1) + par(0) +
           R::dgamma(std::exp(par(1)), 1.0, 1.0/10.0, 1) + par(1) +
           R::dgamma(std::exp(par(2)), 1.0, 1.0/10.0, 1) + par(2) +
           R::dt(std::exp(par(3)), 1.0, 1) + par(3) +
           R::dt(std::exp(par(4)), 1.0, 1) + par(4);
}

// ============================================================================
// Helper: convert par vector to Hyperparams
// ============================================================================
static Hyperparams par_to_hyperg(const arma::vec& par) {
    Hyperparams hg;
    hg.a = std::exp(par(0));
    hg.b = std::exp(par(1));
    hg.c = std::exp(par(2));
    hg.df_extra = 2.0 + std::exp(-par(3));
    hg.lam_shape = 2.0 + std::exp(-par(4));
    return hg;
}

// ============================================================================
// Helper: convert Hyperparams to par vector
// ============================================================================
static arma::vec hyperg_to_par(const Hyperparams& hg) {
    arma::vec par(5);
    par(0) = std::log(hg.a);
    par(1) = std::log(hg.b);
    par(2) = std::log(hg.c);
    par(3) = -std::log(hg.df_extra - 2.0);
    par(4) = -std::log(hg.lam_shape - 2.0);
    return par;
}

// ============================================================================
// Helper: clamp vector to [-10, 10]
// ============================================================================
static arma::vec clamp_par(const arma::vec& par) {
    return arma::clamp(par, -10.0, 10.0);
}

// ============================================================================
// Main MCMC function
// ============================================================================
// [[Rcpp::export]]
Rcpp::List bcm_mcmc_cpp(
    const arma::mat& data,
    int nsamp,
    int thin,
    Rcpp::Nullable<arma::ivec> clust_labels_in,
    double GAMMA,
    double LAMBDA,
    double KMAX_in,
    const std::string& method,
    double df_extra,
    double a_init,
    double b_init,
    double c_init,
    double lam_shape,
    int nRep,
    double nu,
    double temp,
    bool MFM,
    int verbose,
    bool debug = false) {

    int n = data.n_rows;
    int J = data.n_cols;
    int KMAX = (KMAX_in == R_PosInf) ? n : (int)KMAX_in;

    // ====== Compute y.med ======
    // median of diag(cov(t(data))) = median of per-row variances
    arma::vec row_vars(n);
    for (int i = 0; i < n; i++) {
        arma::rowvec row_i = data.row(i);
        row_vars(i) = arma::var(row_i);
    }
    double y_med = arma::median(row_vars);

    // ====== MFM constants ======
    int k_up = std::max(n, (int)R::qpois(1.0 - std::pow(10.0, -12.0), LAMBDA, 1, 0));
    arma::vec logp_nclust(k_up + 1);
    for (int i = 0; i <= k_up; i++) {
        logp_nclust(i) = R::dpois(i, LAMBDA, 1);
    }
    arma::ivec t_seq = arma::regspace<arma::ivec>(1, n);
    arma::vec logVterms = logVee_cpp(t_seq, n, GAMMA, logp_nclust);
    for (int i = KMAX; i < n; i++) {
        logVterms(i) = -std::numeric_limits<double>::infinity();
    }

    // ====== DPM constants ======
    arma::vec HGAMMA(2);
    if (!MFM) {
        HGAMMA(0) = 1.0;
        HGAMMA(1) = 1.0 / GAMMA;
    }

    // ====== Initialize cluster labels ======
    arma::ivec clust_labels(n);
    if (clust_labels_in.isNotNull()) {
        clust_labels = Rcpp::as<arma::ivec>(clust_labels_in);
    } else {
        int init_k = std::min(5, KMAX);
        for (int i = 0; i < n; i++) {
            clust_labels(i) = 1 + (int)(R::runif(0, init_k));
            if (clust_labels(i) > init_k) clust_labels(i) = init_k;
        }
    }
    // Relabel to contiguous 1:k
    relabel_contiguous(clust_labels);
    // Clamp to KMAX
    for (int i = 0; i < n; i++) {
        if (clust_labels(i) > KMAX) clust_labels(i) = KMAX;
    }
    int nclust = clust_labels.max();

    // ====== Compute initial cluster summaries ======
    std::vector<ClusterSummary> clust_summaries = compute_all_summaries(data, clust_labels, nclust);

    // ====== Setup hyperparameters ======
    Hyperparams HYPG;
    arma::vec par_hy(5, arma::fill::zeros);

    if (method == "ck") {
        HYPG.a = 0.5 * y_med;
        HYPG.b = 0.0;
        HYPG.c = 0.0;
        HYPG.df_extra = 2.0;
        HYPG.lam_shape = 2.0;
        par_hy = clamp_par(hyperg_to_par(HYPG));
    } else {
        // Optimize initial hyperparameters
        auto obj_fn = [&](const arma::vec& par) -> double {
            arma::vec cpar = clamp_par(par);
            Hyperparams hg = par_to_hyperg(cpar);
            PostResult pr = logpostFn_cpp(clust_summaries, GAMMA, MFM, logVterms, false, hg);
            return -pr.logpost - logprior_fn(cpar);
        };
        arma::vec par0(5, arma::fill::zeros);
        arma::vec par_hat = clamp_par(bfgs_minimize(obj_fn, par0));
        HYPG = par_to_hyperg(par_hat);
        par_hy = par_hat;
    }

    // ====== Storage arrays ======
    arma::vec lp_store(nsamp);
    arma::imat cluster_store(n, nsamp);
    arma::cube Sigma_store(n, n, nsamp);
    arma::cube Sigma_rb_store(n, n, nsamp);
    arma::mat par_hy_store(5, nsamp);

    int sams_prop = 0;
    int sams_acpt = 0;

    // Debug storage: per thin-iteration tracking
    int total_iters = nsamp * thin;
    arma::vec debug_logpost;
    arma::imat debug_labels;
    arma::ivec debug_nclust;
    if (debug) {
        debug_logpost.set_size(total_iters);
        debug_labels.set_size(n, total_iters);
        debug_nclust.set_size(total_iters);
    }
    int debug_idx = 0;

    int ticker = 0;
    arma::mat co_clust(n, n, arma::fill::value(0.5));

    // Adaptive MH for hyperparameters
    int q_hy = 5;
    double kp_hy = 2.38 / std::sqrt((double)q_hy);
    arma::vec mu_hy = par_hy;
    arma::mat S_hy = arma::eye(q_hy, q_hy) * 1e-2;
    arma::mat R_hy = arma::chol(S_hy);
    double hy_acpt = 0.0;
    double hy_prop = 1e-6;
    double alpha_target = 0.15;

    // Progress bar settings
    int bar_width = 40;
    int bar_update_freq = std::max(1, nsamp / 100);  // update ~every 1%

    // ====================================================================
    // MAIN MCMC LOOP
    // ====================================================================
    for (int samp = 0; samp < nsamp; samp++) {

        for (int skip = 0; skip < thin; skip++) {
            ticker++;
            double wt = 1.0 / std::sqrt(1.0 + ticker);

            // ---- Update co-clustering matrix ----
            co_clust *= (1.0 - wt);
            for (int ci = 0; ci < nclust; ci++) {
                const arma::uvec& mem = clust_summaries[ci].members;
                for (arma::uword a = 0; a < mem.n_elem; a++) {
                    for (arma::uword b = 0; b < mem.n_elem; b++) {
                        co_clust(mem(a), mem(b)) += wt;
                    }
                }
            }
            co_clust.diag().zeros();

            // ---- Compute current log-posterior ----
            PostResult logpost_res = logpostFn_cpp(clust_summaries, GAMMA, MFM, logVterms, false, HYPG);
            double lp_cur = logpost_res.logpost;
            par_hy = clamp_par(hyperg_to_par(HYPG));

            // ---- Hyperparameter update (1st) ----
            if (method == "opt") {
                auto obj_fn = [&](const arma::vec& par) -> double {
                    arma::vec cpar = clamp_par(par);
                    Hyperparams hg = par_to_hyperg(cpar);
                    PostResult pr = logpostFn_cpp(clust_summaries, GAMMA, MFM, logVterms, false, hg);
                    return -pr.logpost - logprior_fn(cpar);
                };
                arma::vec par0(5, arma::fill::zeros);
                arma::vec oo_par = clamp_par(bfgs_minimize(obj_fn, par0));
                HYPG = par_to_hyperg(oo_par);
            } else if (method == "mcmc") {
                hy_prop += 1.0;
                double kappa_hy = kp_hy * std::sqrt(6.0 / R::rgamma(6.0, 1.0));
                arma::vec z(q_hy);
                for (int i = 0; i < q_hy; i++) z(i) = R::rnorm(0.0, 1.0);
                arma::vec par_hy_new = clamp_par(par_hy + kappa_hy * (R_hy.t() * z));
                Hyperparams HYPG_new = par_to_hyperg(par_hy_new);
                PostResult pr_new = logpostFn_cpp(clust_summaries, GAMMA, MFM, logVterms, false, HYPG_new);
                double lp_new = pr_new.logpost;
                double lp_diff = lp_new + logprior_fn(par_hy_new) - lp_cur - logprior_fn(par_hy);
                double alpha = std::min(1.0, std::exp(lp_diff));
                if (R::runif(0, 1) < alpha) {
                    par_hy = par_hy_new;
                    HYPG = HYPG_new;
                    lp_cur = lp_new;
                    hy_acpt += 1.0;
                }
                double incr = std::pow(1.0 / (1.0 + hy_prop), 2.0/3.0);
                kp_hy *= std::exp(incr * (alpha - alpha_target));
                mu_hy += incr * (par_hy - mu_hy);
                arma::vec diff = par_hy - mu_hy;
                S_hy += incr * (diff * diff.t() - S_hy);
                arma::mat S_reg = S_hy;
                S_reg.diag() += 1e-6 * arma::abs(S_hy.diag());
                R_hy = arma::chol(S_reg, "upper");
            }

            // ---- SAMS update ----
            for (int rep = 0; rep < nRep; rep++) {
                sams_prop++;

                // Compute pair selection weights
                arma::mat p_pair(n, n);
                for (int i = 0; i < n; i++) {
                    for (int j = 0; j < n; j++) {
                        p_pair(i, j) = R::dbeta(co_clust(i, j), nu, nu, 0);
                    }
                }
                p_pair.diag().zeros();

                auto [unit_1, unit_2] = get_node_pair_cpp(p_pair);
                int lab_1 = clust_labels(unit_1);
                int lab_2 = clust_labels(unit_2);

                if (lab_1 == lab_2 && nclust < KMAX) {
                    // ============ SPLIT ============
                    // Find all units with the same label
                    arma::uvec same_lab = which_equal(clust_labels, lab_1);
                    // Shuffle ALL m members first, then filter
                    // (matches R: unit.set <- sample(which(...)); unit.set <- unit.set[...])
                    {
                        arma::uvec perm = random_permutation(same_lab.n_elem);
                        arma::uvec shuffled(same_lab.n_elem);
                        for (arma::uword i = 0; i < same_lab.n_elem; i++)
                            shuffled(i) = same_lab(perm(i));
                        same_lab = shuffled;
                    }
                    // Now remove unit_1 and unit_2
                    std::vector<arma::uword> unit_set_vec;
                    for (arma::uword i = 0; i < same_lab.n_elem; i++) {
                        if ((int)same_lab(i) != unit_1 && (int)same_lab(i) != unit_2) {
                            unit_set_vec.push_back(same_lab(i));
                        }
                    }
                    int size_set = unit_set_vec.size();

                    // New labels: unit_2 gets nclust+1
                    arma::ivec new_clust_labels = clust_labels;
                    new_clust_labels(unit_2) = nclust + 1;
                    for (int i = 0; i < size_set; i++) {
                        new_clust_labels(unit_set_vec[i]) = -1;
                    }
                    int new_nclust = nclust + 1;
                    arma::ivec split_labels = {lab_1, new_nclust};

                    // Adjust summaries
                    std::vector<ClusterSummary> new_summaries = clust_summaries;
                    new_summaries[lab_1 - 1] = get_clustsummary_cpp(data.row(unit_1));
                    new_summaries[lab_1 - 1].members = arma::uvec({(arma::uword)unit_1});
                    ClusterSummary cs2 = get_clustsummary_cpp(data.row(unit_2));
                    cs2.members = arma::uvec({(arma::uword)unit_2});
                    new_summaries.push_back(cs2);

                    arma::ivec new_csizes = get_csizes(new_summaries);
                    new_csizes(lab_1 - 1) = 1;
                    new_csizes(new_nclust - 1) = 1;

                    double lp_move = 0.0;

                    if (size_set > 0) {
                        for (int j = 0; j < size_set; j++) {
                            int unit = unit_set_vec[j];
                            // Compute log-probs for 2 split labels
                            arma::vec lps(2);
                            for (int sl = 0; sl < 2; sl++) {
                                lps(sl) = std::log(MFM * GAMMA + new_csizes(split_labels(sl) - 1));
                            }
                            arma::ivec try_labs = split_labels;
                            arma::vec ml = log_marglike_add_Fn_cpp(
                                new_clust_labels, new_summaries, data, unit,
                                try_labs, false, HYPG);
                            lps += ml;
                            lps *= temp;
                            lps -= logsum_cpp(lps);

                            int pick = sample_categorical(lps);
                            lp_move += lps(pick);

                            int cl_pick = split_labels(pick);
                            new_clust_labels(unit) = cl_pick;
                            arma::uvec members = which_equal(new_clust_labels, cl_pick);
                            new_summaries[cl_pick - 1] = get_clustsummary_cpp(data.rows(members));
                            new_summaries[cl_pick - 1].members = members;
                            new_csizes(cl_pick - 1) = new_summaries[cl_pick - 1].size;
                        }
                    }

                    PostResult pr_new = logpostFn_cpp(new_summaries, GAMMA, MFM, logVterms, false, HYPG);
                    double lp_new = pr_new.logpost;
                    double log_alpha = lp_new - lp_cur - lp_move;

                    if (std::log(R::runif(0, 1)) < log_alpha) {
                        clust_labels = new_clust_labels;
                        clust_summaries = new_summaries;
                        nclust = new_nclust;
                        lp_cur = lp_new;
                        sams_acpt++;
                    }

                } else if (lab_1 != lab_2) {
                    // ============ MERGE ============
                    int lab_min = std::min(lab_1, lab_2);
                    int lab_max = std::max(lab_1, lab_2);

                    // Find all units in either cluster
                    arma::uvec merge_set;
                    {
                        std::vector<arma::uword> ms;
                        for (int i = 0; i < n; i++) {
                            if (clust_labels(i) == lab_1 || clust_labels(i) == lab_2) {
                                ms.push_back(i);
                            }
                        }
                        merge_set = arma::conv_to<arma::uvec>::from(ms);
                    }
                    // Random permutation
                    arma::uvec perm = random_permutation(merge_set.n_elem);
                    arma::uvec unit_set_full(merge_set.n_elem);
                    for (arma::uword i = 0; i < merge_set.n_elem; i++) {
                        unit_set_full(i) = merge_set(perm(i));
                    }

                    // Merge: all get lab_min, decrement labels > lab_max
                    arma::ivec new_clust_labels = clust_labels;
                    for (arma::uword i = 0; i < unit_set_full.n_elem; i++) {
                        new_clust_labels(unit_set_full(i)) = lab_min;
                    }
                    for (int i = 0; i < n; i++) {
                        if (new_clust_labels(i) > lab_max) {
                            new_clust_labels(i)--;
                        }
                    }

                    int new_nclust = nclust - 1;
                    std::vector<ClusterSummary> new_summaries;
                    for (int ci = 0; ci < nclust; ci++) {
                        if (ci != lab_max - 1) new_summaries.push_back(clust_summaries[ci]);
                    }
                    // Fix the lab_min cluster (now index lab_min-1 in new_summaries)
                    // But if lab_max < lab_min... actually lab_min = min(lab_1,lab_2) < lab_max
                    // So removing lab_max (0-indexed: lab_max-1) does not shift lab_min's position
                    arma::ivec new_csizes = get_csizes(new_summaries);
                    arma::uvec merged_members = which_equal(new_clust_labels, lab_min);
                    new_summaries[lab_min - 1] = get_clustsummary_cpp(data.rows(merged_members));
                    new_summaries[lab_min - 1].members = merged_members;
                    new_csizes(lab_min - 1) = new_summaries[lab_min - 1].size;

                    PostResult pr_new = logpostFn_cpp(new_summaries, GAMMA, MFM, logVterms, false, HYPG);
                    double lp_new = pr_new.logpost;

                    // --- Reverse split computation ---
                    // Remove unit_1 and unit_2 from unit_set
                    std::vector<arma::uword> unit_set_vec;
                    for (arma::uword i = 0; i < unit_set_full.n_elem; i++) {
                        if ((int)unit_set_full(i) != unit_1 && (int)unit_set_full(i) != unit_2) {
                            unit_set_vec.push_back(unit_set_full(i));
                        }
                    }
                    int size_set = unit_set_vec.size();

                    double lp_move = 0.0;
                    if (size_set > 0) {
                        arma::ivec rev_labels = clust_labels;
                        for (int i = 0; i < size_set; i++) {
                            rev_labels(unit_set_vec[i]) = -1;
                        }
                        arma::ivec split_labels = {lab_1, lab_2};

                        std::vector<ClusterSummary> rev_summaries = clust_summaries;
                        rev_summaries[lab_1 - 1] = get_clustsummary_cpp(data.row(unit_1));
                        rev_summaries[lab_1 - 1].members = arma::uvec({(arma::uword)unit_1});
                        rev_summaries[lab_2 - 1] = get_clustsummary_cpp(data.row(unit_2));
                        rev_summaries[lab_2 - 1].members = arma::uvec({(arma::uword)unit_2});
                        arma::ivec rev_csizes = get_csizes(rev_summaries);
                        rev_csizes(lab_1 - 1) = 1;
                        rev_csizes(lab_2 - 1) = 1;

                        for (int j = 0; j < size_set; j++) {
                            int unit = unit_set_vec[j];
                            arma::vec lps(2);
                            for (int sl = 0; sl < 2; sl++) {
                                lps(sl) = std::log(MFM * GAMMA + rev_csizes(split_labels(sl) - 1));
                            }
                            arma::ivec try_labs = split_labels;
                            arma::vec ml = log_marglike_add_Fn_cpp(
                                rev_labels, rev_summaries, data, unit,
                                try_labs, false, HYPG);
                            lps += ml;
                            lps *= temp;
                            lps -= logsum_cpp(lps);

                            // Deterministic: pick = original label
                            int cl_pick = clust_labels(unit);
                            int pick = -1;
                            for (int sl = 0; sl < 2; sl++) {
                                if (split_labels(sl) == cl_pick) { pick = sl; break; }
                            }
                            lp_move += lps(pick);

                            rev_labels(unit) = cl_pick;
                            arma::uvec members = which_equal(rev_labels, cl_pick);
                            rev_summaries[cl_pick - 1] = get_clustsummary_cpp(data.rows(members));
                            rev_summaries[cl_pick - 1].members = members;
                            rev_csizes(cl_pick - 1) = rev_summaries[cl_pick - 1].size;
                        }
                    }

                    double log_alpha = lp_new + lp_move - lp_cur;

                    if (std::log(R::runif(0, 1)) < log_alpha) {
                        clust_labels = new_clust_labels;
                        clust_summaries = new_summaries;
                        nclust = new_nclust;
                        lp_cur = lp_new;
                        sams_acpt++;
                    }
                }
            } // end SAMS reps

            // ---- Hyperparameter update (2nd) ----
            if (method == "opt") {
                auto obj_fn = [&](const arma::vec& par) -> double {
                    arma::vec cpar = clamp_par(par);
                    Hyperparams hg = par_to_hyperg(cpar);
                    PostResult pr = logpostFn_cpp(clust_summaries, GAMMA, MFM, logVterms, false, hg);
                    return -pr.logpost - logprior_fn(cpar);
                };
                arma::vec par0(5, arma::fill::zeros);
                arma::vec oo_par = clamp_par(bfgs_minimize(obj_fn, par0));
                HYPG = par_to_hyperg(oo_par);
            } else if (method == "mcmc") {
                hy_prop += 1.0;
                double kappa_hy = kp_hy * std::sqrt(6.0 / R::rgamma(6.0, 1.0));
                arma::vec z(q_hy);
                for (int i = 0; i < q_hy; i++) z(i) = R::rnorm(0.0, 1.0);
                arma::vec par_hy_new = clamp_par(par_hy + kappa_hy * (R_hy.t() * z));
                Hyperparams HYPG_new = par_to_hyperg(par_hy_new);
                PostResult pr_new = logpostFn_cpp(clust_summaries, GAMMA, MFM, logVterms, false, HYPG_new);
                double lp_new = pr_new.logpost;
                double lp_diff = lp_new + logprior_fn(par_hy_new) - lp_cur - logprior_fn(par_hy);
                double alpha = std::min(1.0, std::exp(lp_diff));
                if (R::runif(0, 1) < alpha) {
                    par_hy = par_hy_new;
                    HYPG = HYPG_new;
                    lp_cur = lp_new;
                    hy_acpt += 1.0;
                }
                double incr = std::pow(1.0 / (1.0 + hy_prop), 2.0/3.0);
                kp_hy *= std::exp(incr * (alpha - alpha_target));
                mu_hy += incr * (par_hy - mu_hy);
                arma::vec diff = par_hy - mu_hy;
                S_hy += incr * (diff * diff.t() - S_hy);
                arma::mat S_reg = S_hy;
                S_reg.diag() += 1e-6 * arma::abs(S_hy.diag());
                R_hy = arma::chol(S_reg, "upper");
            }

            // ---- Gibbs scan ----
            int n_gibbs = std::min(n, nRep);
            arma::uvec units = sample_without_replacement(n, n_gibbs);

            for (int gi = 0; gi < n_gibbs; gi++) {
                int unit = units(gi);
                int curr_lab = clust_labels(unit);
                clust_labels(unit) = -1;
                bool to_empty = (clust_summaries[curr_lab - 1].size == 1);

                if (to_empty) {
                    // Remove cluster, decrement higher labels
                    clust_summaries.erase(clust_summaries.begin() + (curr_lab - 1));
                    nclust--;
                    for (int i = 0; i < n; i++) {
                        if (clust_labels(i) > curr_lab) clust_labels(i)--;
                    }
                } else {
                    // Redo summary after removing unit
                    arma::uvec members = which_equal(clust_labels, curr_lab);
                    clust_summaries[curr_lab - 1] = get_clustsummary_cpp(data.rows(members));
                    clust_summaries[curr_lab - 1].members = members;
                }

                arma::ivec csizes = get_csizes(clust_summaries);

                // Compute assignment probabilities for all nclust + 1 options
                arma::vec logP(nclust + 1);
                // Existing clusters: log(MFM*GAMMA + csizes[i])
                for (int ci = 0; ci < nclust; ci++) {
                    logP(ci) = std::log(MFM * GAMMA + csizes(ci));
                }
                // New cluster
                double logV_new = (nclust < (int)logVterms.n_elem) ?
                    logVterms(nclust) - logVterms(nclust - 1) : 0.0;
                logP(nclust) = std::log(GAMMA) + MFM * logV_new;

                // Marginal likelihood for each candidate
                arma::ivec try_labs; // empty = try all
                arma::vec ml = log_marglike_add_Fn_cpp(
                    clust_labels, clust_summaries, data, unit,
                    try_labs, true, HYPG);
                logP += ml;

                if (nclust >= KMAX) {
                    logP(nclust) = -std::numeric_limits<double>::infinity();
                }

                int new_lab = sample_categorical(logP) + 1; // 1-based
                clust_labels(unit) = new_lab;

                if (new_lab > nclust) {
                    // New cluster
                    ClusterSummary cs_new = get_clustsummary_cpp(data.row(unit));
                    cs_new.members = arma::uvec({(arma::uword)unit});
                    clust_summaries.push_back(cs_new);
                    nclust++;
                } else {
                    arma::uvec members = which_equal(clust_labels, new_lab);
                    clust_summaries[new_lab - 1] = get_clustsummary_cpp(data.rows(members));
                    clust_summaries[new_lab - 1].members = members;
                }
            }

            // ---- DPM concentration update ----
            if (!MFM) {
                arma::vec HGAMMA_n = {HGAMMA(0) + nclust, HGAMMA(1)};
                double gamma_w = R::rbeta(GAMMA, (double)n);
                GAMMA = R::rgamma(HGAMMA_n(0), 1.0 / (HGAMMA_n(1) - std::log(gamma_w)));
            }

            // ---- Debug: store per-iteration state ----
            if (debug) {
                PostResult dbg_res = logpostFn_cpp(clust_summaries, GAMMA, MFM, logVterms, false, HYPG);
                debug_logpost(debug_idx) = dbg_res.logpost;
                debug_labels.col(debug_idx) = clust_labels;
                debug_nclust(debug_idx) = nclust;
                debug_idx++;
            }

        } // end thinning

        // ---- Store sample ----
        PostResult store_res = logpostFn_cpp(clust_summaries, GAMMA, MFM, logVterms, true, HYPG);
        lp_store(samp) = store_res.logpost;
        cluster_store.col(samp) = clust_labels;
        Sigma_store.slice(samp) = store_res.Sigma;
        Sigma_rb_store.slice(samp) = store_res.Sigma_rb;
        par_hy_store.col(samp) = par_hy;

        // Progress bar
        if (verbose > 0 && ((samp + 1) % bar_update_freq == 0 || samp == nsamp - 1)) {
            double pct = (double)(samp + 1) / nsamp;
            int filled = (int)(pct * bar_width);
            Rprintf("\r  |"  );
            for (int bi = 0; bi < bar_width; bi++) {
                Rprintf(bi < filled ? "=" : " ");
            }
            Rprintf("| %3d%% iter=%d k=%d logp=%.2f",
                    (int)(pct * 100), (samp + 1) * thin, nclust, store_res.logpost);
            if (samp == nsamp - 1) Rprintf("\n");
        }
        // Detailed diagnostics
        if (verbose > 1) {
            int detail_freq = std::max(1, (int)std::round((double)nsamp / (10.0 * verbose)));
            if ((samp + 1) % detail_freq == 0) {
                Rprintf("  HYPG: df_extra=%.3g a=%.3g b=%.3g c=%.3g lam_shape=%.3g\n",
                        HYPG.df_extra, HYPG.a, HYPG.b, HYPG.c, HYPG.lam_shape);
                arma::ivec csizes = get_csizes(clust_summaries);
                Rprintf("  Cluster sizes:");
                for (int i = 0; i < nclust; i++) Rprintf(" %d", csizes(i));
                Rprintf("\n");
            }
        }

        // Check user interrupt periodically
        if ((samp + 1) % 10 == 0) Rcpp::checkUserInterrupt();

    } // end nsamp loop

    double sams_rate = sams_prop > 0 ? (double)sams_acpt / sams_prop : 0.0;
    double hy_rate = hy_prop > 1e-5 ? hy_acpt / hy_prop : 0.0;

    Rcpp::List result = Rcpp::List::create(
        Rcpp::Named("logpost") = lp_store,
        Rcpp::Named("cluster.labels") = cluster_store,
        Rcpp::Named("Sigma") = Sigma_store,
        Rcpp::Named("Sigma.rb") = Sigma_rb_store,
        Rcpp::Named("par.hy") = par_hy_store,
        Rcpp::Named("SAMS") = sams_rate,
        Rcpp::Named("hy.acpt") = hy_rate,
        Rcpp::Named("co.clust") = co_clust
    );

    if (debug) {
        result["debug.logpost"] = debug_logpost;
        result["debug.labels"] = debug_labels;
        result["debug.nclust"] = debug_nclust;
    }

    return result;
}
