#ifndef ABCM_OPTIM_BFGS_H
#define ABCM_OPTIM_BFGS_H

#include <RcppArmadillo.h>
#include <functional>

// Minimal BFGS optimizer for low-dimensional (5D) problems
// Uses numerical gradient via central differences
// obj_fn: function from arma::vec -> double (objective to minimize)
// x0: starting point
// max_iter: max BFGS iterations
// tol: convergence tolerance on gradient norm
// Returns the minimizer
arma::vec bfgs_minimize(
    std::function<double(const arma::vec&)> obj_fn,
    const arma::vec& x0,
    int max_iter = 100,
    double tol = 1e-5);

#endif // ABCM_OPTIM_BFGS_H
