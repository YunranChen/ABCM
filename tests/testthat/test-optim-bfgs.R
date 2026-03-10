# ============================================================
# Tests for optim_bfgs.cpp
# ============================================================

test_that("bfgs_minimize finds minimum of quadratic function", {
  # f(x) = sum((x - c)^2), minimum at c
  center <- c(3.0, -2.0, 1.0)
  obj_fn <- function(x) sum((x - center)^2)
  x0 <- c(0, 0, 0)

  result_cpp <- as.numeric(bfgs_minimize_r(obj_fn, x0))
  result_r <- optim(x0, obj_fn, method = "BFGS")$par

  expect_equal(result_cpp, center, tolerance = 1e-4)
  expect_equal(result_cpp, result_r, tolerance = 1e-4)
})

test_that("bfgs_minimize finds minimum of Rosenbrock function", {
  rosenbrock <- function(x) (1 - x[1])^2 + 100 * (x[2] - x[1]^2)^2
  x0 <- c(-1.0, 1.0)

  result_cpp <- as.numeric(bfgs_minimize_r(rosenbrock, x0))
  result_r <- optim(x0, rosenbrock, method = "BFGS")$par

  expect_equal(result_cpp, c(1, 1), tolerance = 1e-5)
  expect_equal(result_cpp, result_r, tolerance = 1e-5)
})

test_that("bfgs_minimize on hyperparameter objective matches optim", {
  skip_if_not_installed("CholWishart")
  set.seed(77)
  n <- 10; J <- 5
  data <- matrix(rnorm(n * J), n, J)
  labels <- c(rep(1, 4), rep(2, 3), rep(3, 3))

  clust.summaries <- lapply(1:3, function(lab) {
    members <- which(labels == lab)
    res <- .get.clustsummary_r(data[members, , drop = FALSE])
    res$members <- members
    return(res)
  })

  # Build logVterms
  GAMMA <- 1.0; LAMBDA <- 1.0
  k_up <- max(n, qpois(1 - 1e-12, LAMBDA))
  log_probs <- dpois(0:k_up, LAMBDA, log = TRUE)
  logVterms <- as.numeric(.logVee_r(1:n, n, GAMMA, log_probs))

  # Objective: negative logpost + negative log-prior
  logprior_fn <- function(par) {
    dgamma(exp(par[1]), shape = 2, rate = 4, log = TRUE) + par[1] +
      dgamma(exp(par[2]), shape = 1, rate = 10, log = TRUE) + par[2] +
      dgamma(exp(par[3]), shape = 1, rate = 10, log = TRUE) + par[3] +
      dt(exp(par[4]), df = 1, log = TRUE) + par[4] +
      dt(exp(par[5]), df = 1, log = TRUE) + par[5]
  }
  obj_fn <- function(par) {
    par <- pmax(-10, pmin(par, 10))
    hyperg <- list(df_extra = 2 + exp(-par[4]), a = exp(par[1]),
                   b = exp(par[2]), c = exp(par[3]),
                   lam_shape = 2 + exp(-par[5]))
    lp <- .log_marglike_Fn_r(clust.summaries, hyperg)
    return(-lp - logprior_fn(par))
  }

  x0 <- rep(0, 5)
  result_cpp <- as.numeric(bfgs_minimize_r(obj_fn, x0))
  result_r <- optim(x0, obj_fn, method = "BFGS")$par

  # Both should find a finite minimum at a similar location
  expect_true(all(is.finite(result_cpp)))
  expect_true(all(is.finite(result_r)))
  expect_equal(obj_fn(result_cpp), obj_fn(result_r), tolerance = 1e-5)
})
