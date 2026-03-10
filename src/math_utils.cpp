#include "math_utils.h"
#include <cmath>

// [[Rcpp::depends(RcppArmadillo)]]

double logsum_cpp(const arma::vec& x) {
    double mx = x.max();
    return mx + std::log(arma::accu(arma::exp(x - mx)));
}

double logdet_cpp(const arma::mat& A, double nugg) {
    arma::mat B = A;
    B.diag() *= (1.0 + nugg);
    arma::mat L;
    bool ok = arma::chol(L, B, "upper");
    if (!ok) {
        // Fallback: add larger nugget
        B = A;
        B.diag() += 1e-6;
        ok = arma::chol(L, B, "upper");
        if (!ok) return -std::numeric_limits<double>::infinity();
    }
    return 2.0 * arma::accu(arma::log(L.diag()));
}

double lmvgamma_cpp(double a, int p) {
    double out = p * (p - 1.0) / 4.0 * std::log(M_PI);
    for (int j = 1; j <= p; j++) {
        out += R::lgammafn(a + (1.0 - j) / 2.0);
    }
    return out;
}

double norm_frobenius_cpp(const arma::mat& A) {
    return arma::norm(A, "fro");
}

arma::mat Qmat_cpp(int n) {
    arma::mat Qm(n, n);
    // First column: 1/sqrt(n)
    Qm.col(0).fill(1.0 / std::sqrt((double)n));
    // Remaining columns: Helmert contrasts
    if (n > 1) {
        for (int j = 1; j < n; j++) {
            double dj = (double)j;
            double norm_factor = std::sqrt(dj + dj * dj);
            for (int i = 0; i < j - 1; i++) {
                Qm(i, j) = 1.0 / norm_factor;
            }
            Qm(j - 1, j) = -dj / norm_factor;
            for (int i = j; i < n - 1; i++) {
                Qm(i, j) = 0.0;
            }
            Qm(n - 1, j) = 1.0 / norm_factor;
        }
    }
    return Qm;
}

arma::mat tQmult_cpp(const arma::mat& y) {
    int n = y.n_rows;
    int J = y.n_cols;

    if (n == 1) {
        return y.row(0) / std::sqrt(1.0);
    }

    // Cumulative sum along columns
    arma::mat sy(n, J);
    sy.row(0) = y.row(0);
    for (int i = 1; i < n; i++) {
        sy.row(i) = sy.row(i - 1) + y.row(i);
    }

    arma::mat result(n, J);
    // First row: sy[n-1,:] / sqrt(n)
    result.row(0) = sy.row(n - 1) / std::sqrt((double)n);

    // Remaining rows: y[n-1,:] + sy[j-1,:] - (j+1)*y[j-1,:], normalized
    // In R: ty <- y[n,] + sy[-n,,drop=FALSE] - (2:n)*y[-n,,drop=FALSE]
    // result[j,:] = ty[j-1,:] / sqrt(j + j^2) for j = 1..(n-1)
    for (int j = 0; j < n - 1; j++) {
        double jj = j + 1.0; // corresponds to R's 1:(n-1)
        double norm_factor = std::sqrt(jj + jj * jj);
        result.row(j + 1) = (y.row(n - 1) + sy.row(j) - (jj + 1.0) * y.row(j)) / norm_factor;
    }

    return result;
}

double x_sub_m_scalar(double x, int m, bool use_log) {
    if (x < m) return use_log ? -std::numeric_limits<double>::infinity() : 0.0;
    if (m == 0) return use_log ? 0.0 : 1.0;
    double out = 0.0;
    for (int i = 1; i <= m; i++) {
        out += std::log(x + 1.0 - i);
    }
    return use_log ? out : std::exp(out);
}

double x_sup_m_scalar(double x, int m, bool use_log) {
    if (m == 0) return use_log ? std::log(x) : x;
    double out = 0.0;
    for (int i = 1; i <= m; i++) {
        out += std::log(x - 1.0 + i);
    }
    return use_log ? out : std::exp(out);
}

double logVee_single(int t, int n, double gamma, const arma::vec& log_probs) {
    int kmax = log_probs.n_elem;
    arma::vec terms(kmax);
    for (int k = 0; k < kmax; k++) {
        double kk = k + 1.0; // 1-based
        terms(k) = x_sub_m_scalar(kk, t, true) - x_sup_m_scalar(gamma * kk, n, true) + log_probs(k);
    }
    return logsum_cpp(terms);
}

arma::vec logVee_cpp(const arma::ivec& t, int n, double gamma, const arma::vec& log_probs) {
    int len = t.n_elem;
    arma::vec out(len);
    for (int i = 0; i < len; i++) {
        out(i) = logVee_single(t(i), n, gamma, log_probs);
    }
    return out;
}

// Exported R-callable wrappers for testing
// [[Rcpp::export]]
double logsum_cpp_r(const arma::vec& x) { return logsum_cpp(x); }

// [[Rcpp::export]]
double logdet_cpp_r(const arma::mat& A, double nugg = 1e-10) { return logdet_cpp(A, nugg); }

// [[Rcpp::export]]
double lmvgamma_cpp_r(double a, int p) { return lmvgamma_cpp(a, p); }

// [[Rcpp::export]]
arma::mat Qmat_cpp_r(int n) { return Qmat_cpp(n); }

// [[Rcpp::export]]
arma::mat tQmult_cpp_r(const arma::mat& y) { return tQmult_cpp(y); }

// [[Rcpp::export]]
double x_sub_m_cpp_r(double x, int m, bool use_log = false) { return x_sub_m_scalar(x, m, use_log); }

// [[Rcpp::export]]
double x_sup_m_cpp_r(double x, int m, bool use_log = false) { return x_sup_m_scalar(x, m, use_log); }

// [[Rcpp::export]]
arma::vec logVee_cpp_r(const arma::ivec& t, int n, double gamma, const arma::vec& log_probs) {
    return logVee_cpp(t, n, gamma, log_probs);
}
