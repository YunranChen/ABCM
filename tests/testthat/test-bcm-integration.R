test_that("bcm runs and returns correct structure", {
  set.seed(42)
  n <- 10
  J <- 20
  Sigma_true <- rbcm(csizes = c(3, 3, 4))
  L <- chol(Sigma_true)
  data <- t(L) %*% matrix(rnorm(n * J), n, J)

  result <- bcm(data, nsamp = 10, thin = 2, method = "ck",
                nRep = 3, verbose = FALSE)

  # Check structure
  expect_true(is.list(result))
  expect_equal(length(result$logpost), 10)
  expect_equal(dim(result$cluster.labels), c(n, 10))
  expect_equal(dim(result$Sigma), c(n, n, 10))
  expect_equal(dim(result$Sigma.rb), c(n, n, 10))
  expect_equal(dim(result$par.hy), c(5, 10))

  # Check values are finite
  expect_true(all(is.finite(result$logpost)))

  # Check Sigma is symmetric and PD
  Sigma_mean <- apply(result$Sigma, 1:2, mean)
  expect_equal(Sigma_mean, t(Sigma_mean), tolerance = 1e-10)
  expect_true(all(eigen(Sigma_mean, only.values = TRUE)$values > -1e-6))

  # Check cluster labels are valid
  for (s in 1:10) {
    labs <- result$cluster.labels[, s]
    expect_true(all(labs >= 1))
    expect_equal(sort(unique(labs)), 1:max(labs))
  }

  # Check SAMS rate

  expect_true(result$SAMS >= 0 && result$SAMS <= 1)
})

test_that("bcm is reproducible with set.seed", {
  set.seed(100)
  n <- 8
  J <- 15
  Sigma_true <- rbcm(csizes = c(4, 4))
  L <- chol(Sigma_true)
  data <- t(L) %*% matrix(rnorm(n * J), n, J)

  set.seed(123)
  r1 <- bcm(data, nsamp = 5, thin = 1, method = "ck", nRep = 2,
            verbose = FALSE)
  set.seed(123)
  r2 <- bcm(data, nsamp = 5, thin = 1, method = "ck", nRep = 2,
            verbose = FALSE)

  expect_identical(r1$logpost, r2$logpost)
  expect_identical(r1$cluster.labels, r2$cluster.labels)
  expect_equal(r1$Sigma, r2$Sigma)
})

test_that("bcm works with method='opt'", {
  set.seed(42)
  n <- 8
  J <- 15
  Sigma_true <- rbcm(csizes = c(4, 4))
  L <- chol(Sigma_true)
  data <- t(L) %*% matrix(rnorm(n * J), n, J)

  result <- bcm(data, nsamp = 5, thin = 2, method = "opt",
                nRep = 2, verbose = FALSE)
  expect_true(all(is.finite(result$logpost)))
})

test_that("bcm works with DPM (MFM=FALSE)", {
  set.seed(42)
  n <- 8
  J <- 15
  Sigma_true <- rbcm(csizes = c(4, 4))
  L <- chol(Sigma_true)
  data <- t(L) %*% matrix(rnorm(n * J), n, J)

  result <- bcm(data, nsamp = 5, thin = 2, method = "ck",
                nRep = 2, MFM = FALSE, verbose = FALSE)
  expect_true(all(is.finite(result$logpost)))
})

test_that("rbcm generates valid covariance matrix", {
  set.seed(42)
  csizes <- c(3, 5, 6, 6)
  Sigma <- rbcm(csizes = csizes)
  n <- sum(csizes)
  expect_equal(dim(Sigma), c(n, n))
  expect_equal(Sigma, t(Sigma), tolerance = 1e-10)
  evals <- eigen(Sigma, only.values = TRUE)$values
  expect_true(all(evals > 0))
})

test_that("bcm.oracle returns valid covariance estimate", {
  set.seed(42)
  n <- 10
  J <- 30
  csizes <- c(3, 3, 4)
  Sigma_true <- rbcm(csizes = csizes)
  L <- chol(Sigma_true)
  data <- t(L) %*% matrix(rnorm(n * J), n, J)
  labels <- rep(1:3, csizes)

  for (m in c("mle", "ck")) {
    Sigma_hat <- bcm.oracle(data, labels, method = m)
    expect_equal(dim(Sigma_hat), c(n, n))
    expect_equal(Sigma_hat, t(Sigma_hat), tolerance = 1e-10)
  }
})

# ============================================================
# Debug mode tests
# ============================================================

test_that("bcm debug mode returns per-iteration intermediates", {
  set.seed(200)
  n <- 8; J <- 15
  Sigma_true <- rbcm(csizes = c(4, 4))
  L <- chol(Sigma_true)
  data <- t(L) %*% matrix(rnorm(n * J), n, J)

  result <- bcm(data, nsamp = 3, thin = 2, method = "ck",
                nRep = 2, verbose = FALSE, debug = TRUE)

  # Debug fields should exist
  expect_true("debug.logpost" %in% names(result))
  expect_true("debug.labels" %in% names(result))
  expect_true("debug.nclust" %in% names(result))

  # Dimensions: nsamp * thin = 3 * 2 = 6 iterations
  total_iters <- 3 * 2
  expect_equal(length(result$debug.logpost), total_iters)
  expect_equal(ncol(result$debug.labels), total_iters)
  expect_equal(nrow(result$debug.labels), n)
  expect_equal(length(result$debug.nclust), total_iters)

  # All logpost values should be finite

  expect_true(all(is.finite(result$debug.logpost)))

  # All cluster labels should be positive
  expect_true(all(result$debug.labels >= 1))

  # nclust should be consistent with labels
  for (i in 1:total_iters) {
    labs <- result$debug.labels[, i]
    expect_equal(result$debug.nclust[i], max(labs))
  }
})

test_that("bcm debug=FALSE does not return debug fields", {
  set.seed(201)
  n <- 8; J <- 15
  Sigma_true <- rbcm(csizes = c(4, 4))
  L <- chol(Sigma_true)
  data <- t(L) %*% matrix(rnorm(n * J), n, J)

  result <- bcm(data, nsamp = 3, thin = 1, method = "ck",
                nRep = 2, verbose = FALSE, debug = FALSE)

  expect_false("debug.logpost" %in% names(result))
  expect_false("debug.labels" %in% names(result))
  expect_false("debug.nclust" %in% names(result))
})

# ============================================================
# Posterior recovery tests
# ============================================================

test_that("bcm method='ck' recovers block structure", {
  skip_on_cran()
  set.seed(300)
  csizes_true <- c(3, 3, 4)
  n <- sum(csizes_true)
  J <- 200
  # Build a Sigma with clear block structure
  Sigma_true <- diag(n)
  true_labels <- rep(1:3, csizes_true)
  for (i in 1:n) for (j in 1:n) {
    if (i != j && true_labels[i] == true_labels[j])
      Sigma_true[i, j] <- 0.6
  }
  L <- chol(Sigma_true)
  data <- t(L) %*% matrix(rnorm(n * J), n, J)

  result <- bcm(data, nsamp = 1000, thin = 5, method = "ck",
                nRep = 3, verbose = FALSE)

  # Posterior mean of Sigma.rb (discard first half as burn-in)
  burnin <- 500
  Sigma_mean <- apply(result$Sigma.rb[, , (burnin + 1):1000], 1:2, mean)

  # Should be symmetric, PD
  expect_equal(Sigma_mean, t(Sigma_mean), tolerance = 1e-8)
  evals <- eigen(Sigma_mean, only.values = TRUE)$values
  expect_true(all(evals > 0))

  # Block structure: within-block entries should be larger than between-block
  within_vals <- c()
  between_vals <- c()
  for (i in 1:n) {
    for (j in 1:n) {
      if (i != j) {
        if (true_labels[i] == true_labels[j]) {
          within_vals <- c(within_vals, abs(Sigma_mean[i, j]))
        } else {
          between_vals <- c(between_vals, abs(Sigma_mean[i, j]))
        }
      }
    }
  }
  # Average within-block covariance should exceed average between-block
  expect_true(mean(within_vals) > mean(between_vals))
})

test_that("bcm method='mcmc' recovers block structure and updates hyperparams", {
  skip_on_cran()
  set.seed(301)
  csizes_true <- c(3, 3, 4)
  n <- sum(csizes_true)
  J <- 200
  # Build a Sigma with clear block structure
  Sigma_true <- diag(n)
  true_labels <- rep(1:3, csizes_true)
  for (i in 1:n) for (j in 1:n) {
    if (i != j && true_labels[i] == true_labels[j])
      Sigma_true[i, j] <- 0.6
  }
  L <- chol(Sigma_true)
  data <- t(L) %*% matrix(rnorm(n * J), n, J)

  result <- bcm(data, nsamp = 1000, thin = 5, method = "mcmc",
                nRep = 3, verbose = FALSE)

  # All logpost finite
  expect_true(all(is.finite(result$logpost)))

  # Hyperparameter MH acceptance rate should be > 0
  expect_true(result$hy.acpt > 0)
  expect_true(result$hy.acpt <= 1)

  # par.hy should vary across samples (hyperparams being updated)
  par_hy_var <- apply(result$par.hy, 1, var)
  expect_true(all(par_hy_var > 0))

  # Block structure recovery (same check as method='ck')
  burnin <- 500
  Sigma_mean <- apply(result$Sigma.rb[, , (burnin + 1):1000], 1:2, mean)

  within_vals <- c()
  between_vals <- c()
  for (i in 1:n) {
    for (j in 1:n) {
      if (i != j) {
        if (true_labels[i] == true_labels[j]) {
          within_vals <- c(within_vals, abs(Sigma_mean[i, j]))
        } else {
          between_vals <- c(between_vals, abs(Sigma_mean[i, j]))
        }
      }
    }
  }
  expect_true(mean(within_vals) > mean(between_vals))
})

test_that("method='ck' vs method='mcmc' both produce valid output", {
  skip_on_cran()
  set.seed(302)
  n <- 8; J <- 30
  Sigma_true <- rbcm(csizes = c(4, 4))
  L <- chol(Sigma_true)
  data <- t(L) %*% matrix(rnorm(n * J), n, J)

  r_ck <- bcm(data, nsamp = 100, thin = 3, method = "ck",
              nRep = 2, verbose = FALSE)
  r_mcmc <- bcm(data, nsamp = 100, thin = 3, method = "mcmc",
                nRep = 2, verbose = FALSE)

  # Both should have finite logpost
  expect_true(all(is.finite(r_ck$logpost)))
  expect_true(all(is.finite(r_mcmc$logpost)))

  # Both Sigma means should be symmetric PD
  for (res in list(r_ck, r_mcmc)) {
    Sigma_mean <- apply(res$Sigma.rb, 1:2, mean)
    expect_equal(Sigma_mean, t(Sigma_mean), tolerance = 1e-8)
    evals <- eigen(Sigma_mean, only.values = TRUE)$values
    expect_true(all(evals > 0))
  }

  # method='ck' should have constant par.hy (fixed hyperparams -> par_hy stays at init)
  # method='mcmc' should have varying par.hy
  mcmc_par_var <- apply(r_mcmc$par.hy, 1, var)
  expect_true(any(mcmc_par_var > 0))
})

test_that("longer chain is closer to truth than shorter chain", {
  skip_on_cran()
  set.seed(303)
  csizes_true <- c(4, 4)
  n <- sum(csizes_true)
  J <- 30
  # Build a clear block structure Sigma
  Sigma_true <- diag(n)
  true_labels <- rep(1:2, csizes_true)
  for (i in 1:n) for (j in 1:n) {
    if (i != j && true_labels[i] == true_labels[j])
      Sigma_true[i, j] <- 0.6
  }
  L <- chol(Sigma_true)
  data <- t(L) %*% matrix(rnorm(n * J), n, J)

  # Very short chain: 10 samples, no burn-in discard
  r_short <- bcm(data, nsamp = 10, thin = 1, method = "ck",
                 nRep = 2, verbose = FALSE)
  # Long chain: 2000 samples, use second half
  r_long <- bcm(data, nsamp = 2000, thin = 2, method = "ck",
                nRep = 2, verbose = FALSE)

  Sigma_short <- apply(r_short$Sigma.rb, 1:2, mean)
  Sigma_long <- apply(r_long$Sigma.rb[, , 1001:2000], 1:2, mean)

  frob_short <- norm(Sigma_short - Sigma_true, "F")
  frob_long <- norm(Sigma_long - Sigma_true, "F")

  # Long chain posterior mean should be closer to truth
  expect_true(frob_long < frob_short)
})
