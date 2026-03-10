#include "optim_bfgs.h"
#include <cmath>
#include <algorithm>

// [[Rcpp::depends(RcppArmadillo)]]

// Numerical gradient via central differences
static arma::vec numerical_gradient(
    std::function<double(const arma::vec&)> fn,
    const arma::vec& x,
    double eps = 1e-5) {

    int p = x.n_elem;
    arma::vec grad(p);
    arma::vec x_plus = x;
    arma::vec x_minus = x;

    for (int i = 0; i < p; i++) {
        x_plus(i) = x(i) + eps;
        x_minus(i) = x(i) - eps;
        grad(i) = (fn(x_plus) - fn(x_minus)) / (2.0 * eps);
        x_plus(i) = x(i);
        x_minus(i) = x(i);
    }
    return grad;
}

// Backtracking line search (Armijo condition)
static double line_search(
    std::function<double(const arma::vec&)> fn,
    const arma::vec& x,
    const arma::vec& direction,
    const arma::vec& grad,
    double f0,
    double c1 = 1e-4,
    double rho = 0.5) {

    double alpha = 1.0;
    double gd = arma::dot(grad, direction);

    // Ensure descent direction
    if (gd > 0) return 0.0;

    for (int i = 0; i < 30; i++) {
        double f_new = fn(x + alpha * direction);
        if (f_new <= f0 + c1 * alpha * gd) {
            return alpha;
        }
        alpha *= rho;
    }
    return alpha;
}

arma::vec bfgs_minimize(
    std::function<double(const arma::vec&)> obj_fn,
    const arma::vec& x0,
    int max_iter,
    double tol) {

    int p = x0.n_elem;
    arma::vec x = x0;
    arma::mat H = arma::eye(p, p); // Initial inverse Hessian approximation
    arma::vec grad = numerical_gradient(obj_fn, x);
    double f = obj_fn(x);

    for (int iter = 0; iter < max_iter; iter++) {
        double grad_norm = arma::norm(grad);
        if (grad_norm < tol) break;

        // Search direction
        arma::vec d = -H * grad;

        // Line search
        double alpha = line_search(obj_fn, x, d, grad, f);
        if (alpha <= 0) break;

        arma::vec s = alpha * d;
        arma::vec x_new = x + s;
        double f_new = obj_fn(x_new);
        arma::vec grad_new = numerical_gradient(obj_fn, x_new);
        arma::vec y = grad_new - grad;

        double sy = arma::dot(s, y);
        if (sy > 1e-10) {
            // BFGS update of inverse Hessian
            arma::mat I = arma::eye(p, p);
            double rho_val = 1.0 / sy;
            arma::mat sy_outer = s * y.t();
            arma::mat ss_outer = s * s.t();
            H = (I - rho_val * sy_outer) * H * (I - rho_val * y * s.t()) +
                rho_val * ss_outer;
        }

        x = x_new;
        f = f_new;
        grad = grad_new;
    }

    return x;
}

// R-callable wrapper for testing
// [[Rcpp::export]]
arma::vec bfgs_minimize_r(Rcpp::Function obj_fn_r, const arma::vec& x0,
                          int max_iter = 100, double tol = 1e-5) {
    auto obj_fn = [&](const arma::vec& x) -> double {
        return Rcpp::as<double>(obj_fn_r(x));
    };
    return bfgs_minimize(obj_fn, x0, max_iter, tol);
}
