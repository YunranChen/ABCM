# ============================================================
# Tests comparing C++ bcm_mcmc vs pure R bcm
# niter = 10000, n = 30, J = 20, data from rbcm
# ============================================================

# Source the pure R implementation in a separate environment
.bcm_r_env <- local({
  env <- new.env(parent = globalenv())
  r_file <- normalizePath(test_path("..", "..", "..", "bcm-newcodes0719.R"),
                          mustWork = FALSE)
  if (file.exists(r_file)) {
    source(r_file, local = env)
  }
  env
})

.has_r_reference <- exists("bcm", envir = .bcm_r_env)

test_that("Rcpp 'mcmc' produces similar output as R 'mcmc'", {
  skip_on_cran()
  skip_if_not_installed("CholWishart")
  skip_if_not_installed("Matrix")
  skip_if(!.has_r_reference, "Pure R bcm-newcodes0719.R not found")

  set.seed(42)
  csizes_true <- c(10, 10, 10)
  n <- 30; J <- 20
  Sigma_true <- rbcm(csizes = csizes_true)
  L <- chol(Sigma_true)
  data <- t(L) %*% matrix(rnorm(n * J), n, J)

  # C++ version: nsamp=1000, thin=10 -> 10000 total iterations
  set.seed(100)
  res_cpp <- bcm(data, nsamp = 1000, thin = 10, method = "mcmc",
                 nRep = 3, verbose = FALSE)

  # Pure R version (different seed — independent chains targeting same posterior)
  set.seed(200)
  bcm_r <- get("bcm", envir = .bcm_r_env)
  res_r <- bcm_r(data, nsamp = 1000, thin = 10, method = "mcmc",
                 nRep = 3, verbose = FALSE)

  # Both should have finite logpost
  expect_true(all(is.finite(res_cpp$logpost)))
  expect_true(all(is.finite(res_r$logpost)))

  # Discard first half as burn-in
  idx <- 501:1000

  # Posterior mean of Sigma.rb
  Sigma_mean_cpp <- apply(res_cpp$Sigma.rb[, , idx], 1:2, mean)
  Sigma_mean_r <- apply(res_r$Sigma.rb[, , idx], 1:2, mean)

  # Both posterior means should be symmetric PD
  expect_equal(Sigma_mean_cpp, t(Sigma_mean_cpp), tolerance = 1e-8)
  expect_equal(Sigma_mean_r, t(Sigma_mean_r), tolerance = 1e-8)
  expect_true(all(eigen(Sigma_mean_cpp, only.values = TRUE)$values > 0))
  expect_true(all(eigen(Sigma_mean_r, only.values = TRUE)$values > 0))

  # C++ and R posterior means should be close to each other
  # (relative Frobenius norm of difference)
  frob_diff <- norm(Sigma_mean_cpp - Sigma_mean_r, "F") /
               norm(Sigma_mean_r, "F")
  expect_true(frob_diff < 0.5)

  # Logpost distributions should overlap: means within 2 SDs
  lp_mean_cpp <- mean(res_cpp$logpost[idx])
  lp_mean_r <- mean(res_r$logpost[idx])
  lp_sd <- max(sd(res_cpp$logpost[idx]), sd(res_r$logpost[idx]))
  expect_true(abs(lp_mean_cpp - lp_mean_r) < 2 * lp_sd)
})

test_that("Rcpp 'ck' produces similar output as R 'ck'", {
  skip_on_cran()
  skip_if_not_installed("CholWishart")
  skip_if_not_installed("Matrix")
  skip_if(!.has_r_reference, "Pure R bcm-newcodes0719.R not found")

  set.seed(43)
  csizes_true <- c(10, 10, 10)
  n <- 30; J <- 20
  Sigma_true <- rbcm(csizes = csizes_true)
  L <- chol(Sigma_true)
  data <- t(L) %*% matrix(rnorm(n * J), n, J)

  # C++ version: nsamp=1000, thin=10 -> 10000 total iterations
  set.seed(101)
  res_cpp <- bcm(data, nsamp = 1000, thin = 10, method = "ck",
                 nRep = 3, verbose = FALSE)

  # Pure R version
  set.seed(201)
  bcm_r <- get("bcm", envir = .bcm_r_env)
  res_r <- bcm_r(data, nsamp = 1000, thin = 10, method = "ck",
                 nRep = 3, verbose = FALSE)

  # Both should have finite logpost
  expect_true(all(is.finite(res_cpp$logpost)))
  expect_true(all(is.finite(res_r$logpost)))

  # Discard first half as burn-in
  idx <- 501:1000

  # Posterior mean of Sigma.rb
  Sigma_mean_cpp <- apply(res_cpp$Sigma.rb[, , idx], 1:2, mean)
  Sigma_mean_r <- apply(res_r$Sigma.rb[, , idx], 1:2, mean)

  # Both posterior means should be symmetric PD
  expect_equal(Sigma_mean_cpp, t(Sigma_mean_cpp), tolerance = 1e-8)
  expect_equal(Sigma_mean_r, t(Sigma_mean_r), tolerance = 1e-8)
  expect_true(all(eigen(Sigma_mean_cpp, only.values = TRUE)$values > 0))
  expect_true(all(eigen(Sigma_mean_r, only.values = TRUE)$values > 0))

  # C++ and R posterior means should be close to each other
  frob_diff <- norm(Sigma_mean_cpp - Sigma_mean_r, "F") /
               norm(Sigma_mean_r, "F")
  expect_true(frob_diff < 0.5)

  # Logpost distributions should overlap: means within 2 SDs
  lp_mean_cpp <- mean(res_cpp$logpost[idx])
  lp_mean_r <- mean(res_r$logpost[idx])
  lp_sd <- max(sd(res_cpp$logpost[idx]), sd(res_r$logpost[idx]))
  expect_true(abs(lp_mean_cpp - lp_mean_r) < 2 * lp_sd)
})
