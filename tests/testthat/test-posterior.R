# ============================================================
# Tests for posterior.cpp
# ============================================================

# Helper to build test summaries and logVterms
.make_test_setup <- function(seed = 10) {
  set.seed(seed)
  n <- 10; J <- 5
  data <- matrix(rnorm(n * J), n, J)
  labels <- c(rep(1, 4), rep(2, 3), rep(3, 3))

  clust.summaries <- lapply(1:3, function(lab) {
    members <- which(labels == lab)
    res <- .get.clustsummary_r(data[members, , drop = FALSE])
    res$members <- members
    return(res)
  })

  GAMMA <- 1.0; LAMBDA <- 1.0
  k_up <- max(n, qpois(1 - 1e-12, LAMBDA))
  log_probs <- dpois(0:k_up, LAMBDA, log = TRUE)
  logVterms <- as.numeric(.logVee_r(1:n, n, GAMMA, log_probs))
  hyperg <- list(df_extra = 2, a = 0.5, b = 0, c = 0, lam_shape = 2)

  list(data = data, labels = labels, clust.summaries = clust.summaries,
       GAMMA = GAMMA, logVterms = logVterms, hyperg = hyperg, n = n, J = J)
}

test_that("logpostFn_cpp matches R in MFM case", {
  skip_if_not_installed("CholWishart")
  s <- .make_test_setup(10)

  result_cpp <- logpostFn_cpp_r(s$clust.summaries, s$GAMMA, MFM = TRUE,
                                 s$logVterms, getSigma = FALSE, s$hyperg)
  result_r <- .logpostFn_r(s$clust.summaries, s$GAMMA, MFM = TRUE,
                            s$logVterms, getSigma = FALSE, hyperg = s$hyperg)

  expect_equal(as.numeric(result_cpp$logpost), as.numeric(result_r$logpost), tolerance = 1e-6)
})

test_that("logpostFn_cpp matches R in DPM case", {
  skip_if_not_installed("CholWishart")
  s <- .make_test_setup(20)

  result_cpp <- logpostFn_cpp_r(s$clust.summaries, s$GAMMA, MFM = FALSE,
                                 s$logVterms, getSigma = FALSE, s$hyperg)
  result_r <- .logpostFn_r(s$clust.summaries, s$GAMMA, MFM = FALSE,
                            s$logVterms, getSigma = FALSE, hyperg = s$hyperg)

  expect_equal(as.numeric(result_cpp$logpost), as.numeric(result_r$logpost), tolerance = 1e-6)
})

test_that("MFM and DPM produce different logpost values", {
  skip_if_not_installed("CholWishart")
  s <- .make_test_setup(30)

  mfm <- logpostFn_cpp_r(s$clust.summaries, s$GAMMA, MFM = TRUE,
                          s$logVterms, getSigma = FALSE, s$hyperg)
  dpm <- logpostFn_cpp_r(s$clust.summaries, s$GAMMA, MFM = FALSE,
                          s$logVterms, getSigma = FALSE, s$hyperg)

  expect_true(abs(mfm$logpost - dpm$logpost) > 1e-6)
})

test_that("logpostFn_cpp getSigma=TRUE returns valid Sigma (MFM and DPM)", {
  s <- .make_test_setup(40)

  for (mfm_flag in c(TRUE, FALSE)) {
    result <- logpostFn_cpp_r(s$clust.summaries, s$GAMMA, MFM = mfm_flag,
                               s$logVterms, getSigma = TRUE, s$hyperg)

    # Sigma should be n x n, symmetric, PD
    expect_equal(dim(result$Sigma), c(s$n, s$n))
    expect_equal(result$Sigma, t(result$Sigma), tolerance = 1e-10)
    evals <- eigen(result$Sigma, only.values = TRUE)$values
    expect_true(all(evals > 0))

    # Sigma.rb should also be n x n, symmetric, PD
    expect_equal(dim(result$Sigma.rb), c(s$n, s$n))
    expect_equal(result$Sigma.rb, t(result$Sigma.rb), tolerance = 1e-10)
    evals_rb <- eigen(result$Sigma.rb, only.values = TRUE)$values
    expect_true(all(evals_rb > 0))
  }
})

test_that("construct_Sigma_cpp matches R construction", {
  skip_if_not_installed("Matrix")
  set.seed(50)
  csizes <- c(4L, 3L, 3L)
  k <- 3; n <- sum(csizes)

  # Create members lists (1-based for R, summary has 1-based members)
  members_list <- list(1:4, 5:7, 8:10)
  clust.summaries <- lapply(1:k, function(j) {
    list(size = csizes[j], eta0 = rnorm(5),
         etaSS = rexp(1), members = members_list[[j]])
  })

  # Fixed A and lambda (no randomness)
  A <- rWishart(1, k + 2, diag(k))[, , 1]
  A <- solve(A)  # make it look like an inv-Wishart draw
  lambda <- rexp(k)

  result_cpp <- construct_Sigma_cpp_r(A, lambda, csizes, clust.summaries)
  result_r <- .construct_Sigma_r(A, lambda, csizes, members_list)

  expect_equal(result_cpp, result_r, tolerance = 1e-10)
})

test_that("construct_Sigma_cpp matches R with permuted members", {
  skip_if_not_installed("Matrix")
  set.seed(55)
  csizes <- c(3L, 4L, 3L)
  k <- 3; n <- sum(csizes)

  # Permuted members (not contiguous)
  members_list <- list(c(2, 5, 8), c(1, 3, 6, 9), c(4, 7, 10))
  clust.summaries <- lapply(1:k, function(j) {
    list(size = csizes[j], eta0 = rnorm(4),
         etaSS = rexp(1), members = members_list[[j]])
  })

  A <- solve(rWishart(1, k + 2, diag(k))[, , 1])
  lambda <- rexp(k)

  result_cpp <- construct_Sigma_cpp_r(A, lambda, csizes, clust.summaries)
  result_r <- .construct_Sigma_r(A, lambda, csizes, members_list)

  expect_equal(result_cpp, result_r, tolerance = 1e-10)
})

test_that("rInvWishart_cpp produces symmetric PD matrices with correct mean", {
  set.seed(60)
  p <- 4
  df <- p + 5  # well above p+1 so mean exists
  scale <- rWishart(1, p + 2, diag(p))[, , 1]

  n_draws <- 5000
  draws <- array(0, c(p, p, n_draws))
  for (i in 1:n_draws) {
    W <- rInvWishart_cpp_r(df, scale)
    # Each draw should be symmetric and PD
    expect_equal(W, t(W), tolerance = 1e-10)
    evals <- eigen(W, only.values = TRUE)$values
    expect_true(all(evals > 0))
    draws[, , i] <- W
  }

  # Mean should approximate scale / (df - p - 1)
  expected_mean <- scale / (df - p - 1)
  sample_mean <- apply(draws, 1:2, mean)
  # Allow generous tolerance for Monte Carlo error
  expect_equal(sample_mean, expected_mean, tolerance = 1e-3)
})
