#ifndef ABCM_MATH_UTILS_H
#define ABCM_MATH_UTILS_H

#include <RcppArmadillo.h>

// Log-sum-exp trick for numerical stability
double logsum_cpp(const arma::vec& x);

// Log-determinant via Cholesky with nugget for stability
double logdet_cpp(const arma::mat& A, double nugg = 1e-10);

// Log multivariate gamma function
// log Gamma_p(a) = p(p-1)/4 * log(pi) + sum_{j=1}^{p} lgamma(a + (1-j)/2)
double lmvgamma_cpp(double a, int p);

// Frobenius norm
double norm_frobenius_cpp(const arma::mat& A);

// Helmert-like orthogonal Q matrix (n x n)
arma::mat Qmat_cpp(int n);

// Efficient Q^T * y without forming Q explicitly
arma::mat tQmult_cpp(const arma::mat& y);

// Falling factorial x^{(m)} = x(x-1)...(x-m+1), scalar version
double x_sub_m_scalar(double x, int m, bool use_log = false);

// Rising factorial x^{bar{m}} = x(x+1)...(x+m-1), scalar version
double x_sup_m_scalar(double x, int m, bool use_log = false);

// logVee: log of V_n(t) coefficients for MFM
// Vectorized over t
arma::vec logVee_cpp(const arma::ivec& t, int n, double gamma, const arma::vec& log_probs);

// Single-value logVee
double logVee_single(int t, int n, double gamma, const arma::vec& log_probs);

#endif // ABCM_MATH_UTILS_H
