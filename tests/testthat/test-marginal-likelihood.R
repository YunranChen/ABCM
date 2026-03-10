# ============================================================
# Tests for marginal_likelihood.cpp
# ============================================================

test_that("log_marglike_Fn_cpp matches R with default hyperparams", {
  skip_if_not_installed("CholWishart")
  set.seed(10)
  n <- 10; J <- 5
  data <- matrix(rnorm(n * J), n, J)
  labels <- c(rep(1, 4), rep(2, 3), rep(3, 3))

  clust.summaries <- lapply(1:3, function(lab) {
    members <- which(labels == lab)
    res <- .get.clustsummary_r(data[members, , drop = FALSE])
    res$members <- members
    return(res)
  })

  hyperg <- list(df_extra = 2, a = 0.5, b = 0, c = 0, lam_shape = 2)

  expected <- .log_marglike_Fn_r(clust.summaries, hyperg)
  result_cpp <- log_marglike_Fn_cpp_r(clust.summaries, hyperg)
  expect_equal(as.numeric(result_cpp), as.numeric(expected), tolerance = 1e-6)
})

test_that("log_marglike_Fn_cpp matches R with non-zero b, c", {
  skip_if_not_installed("CholWishart")
  set.seed(20)
  n <- 12; J <- 4
  data <- matrix(rnorm(n * J), n, J)
  labels <- c(rep(1, 5), rep(2, 4), rep(3, 3))

  clust.summaries <- lapply(1:3, function(lab) {
    members <- which(labels == lab)
    res <- .get.clustsummary_r(data[members, , drop = FALSE])
    res$members <- members
    return(res)
  })

  hyperg <- list(df_extra = 3, a = 1.0, b = 0.5, c = 0.3, lam_shape = 3)

  expected <- .log_marglike_Fn_r(clust.summaries, hyperg)
  result_cpp <- log_marglike_Fn_cpp_r(clust.summaries, hyperg)
  expect_equal(as.numeric(result_cpp), as.numeric(expected), tolerance = 1e-6)
})

test_that("log_marglike_Fn_cpp handles clusters with singletons", {
  skip_if_not_installed("CholWishart")
  set.seed(30)
  n <- 6; J <- 3
  data <- matrix(rnorm(n * J), n, J)
  labels <- c(1, 2, 2, 2, 3, 3)

  clust.summaries <- lapply(1:3, function(lab) {
    members <- which(labels == lab)
    res <- .get.clustsummary_r(data[members, , drop = FALSE])
    res$members <- members
    return(res)
  })

  hyperg <- list(df_extra = 2, a = 0.5, b = 0, c = 0, lam_shape = 2)

  expected <- .log_marglike_Fn_r(clust.summaries, hyperg)
  result_cpp <- log_marglike_Fn_cpp_r(clust.summaries, hyperg)
  expect_equal(as.numeric(result_cpp), as.numeric(expected), tolerance = 1e-6)
})

test_that("log_marglike_add_Fn_cpp matches R for all labels + new cluster", {
  skip_if_not_installed("CholWishart")
  set.seed(40)
  n <- 10; J <- 5
  data <- matrix(rnorm(n * J), n, J)
  labels_full <- c(rep(1, 4), rep(2, 3), rep(3, 3))
  unit <- 3  # 1-based, remove this unit

  # Build summaries without unit
  labels_minus <- labels_full
  labels_minus[unit] <- -1
  k <- 3
  clust.summaries <- lapply(1:k, function(lab) {
    members <- which(labels_minus == lab)
    res <- .get.clustsummary_r(data[members, , drop = FALSE])
    res$members <- members
    return(res)
  })

  hyperg <- list(df_extra = 2, a = 0.5, b = 0, c = 0, lam_shape = 2)

  expected <- .log_marglike_add_Fn_r(labels_minus, clust.summaries, data,
                                      unit, try.labels = NULL,
                                      try.new = TRUE, hyperg = hyperg)
  result_cpp <- as.numeric(log_marglike_add_Fn_cpp_r(
    as.integer(labels_minus), clust.summaries, data, unit,
    try_labels_in = NULL, try_new = TRUE, hyperg_list_in = hyperg))

  expect_equal(result_cpp, expected, tolerance = 1e-6)
})

test_that("log_marglike_add_Fn_cpp with specific try_labels", {
  skip_if_not_installed("CholWishart")
  set.seed(50)
  n <- 10; J <- 4
  data <- matrix(rnorm(n * J), n, J)
  labels_full <- c(rep(1, 4), rep(2, 3), rep(3, 3))
  unit <- 5

  labels_minus <- labels_full
  labels_minus[unit] <- -1
  clust.summaries <- lapply(1:3, function(lab) {
    members <- which(labels_minus == lab)
    res <- .get.clustsummary_r(data[members, , drop = FALSE])
    res$members <- members
    return(res)
  })

  hyperg <- list(df_extra = 2, a = 0.5, b = 0, c = 0, lam_shape = 2)
  try_labs <- c(1L, 3L)

  expected <- .log_marglike_add_Fn_r(labels_minus, clust.summaries, data,
                                      unit, try.labels = try_labs,
                                      try.new = TRUE, hyperg = hyperg)
  result_cpp <- as.numeric(log_marglike_add_Fn_cpp_r(
    as.integer(labels_minus), clust.summaries, data, unit,
    try_labels_in = try_labs, try_new = TRUE, hyperg_list_in = hyperg))

  expect_equal(result_cpp, expected, tolerance = 1e-6)
})

test_that("log_marglike_add_Fn_cpp with try_new=FALSE", {
  skip_if_not_installed("CholWishart")
  set.seed(60)
  n <- 8; J <- 3
  data <- matrix(rnorm(n * J), n, J)
  labels_full <- c(rep(1, 4), rep(2, 4))
  unit <- 2

  labels_minus <- labels_full
  labels_minus[unit] <- -1
  clust.summaries <- lapply(1:2, function(lab) {
    members <- which(labels_minus == lab)
    res <- .get.clustsummary_r(data[members, , drop = FALSE])
    res$members <- members
    return(res)
  })

  hyperg <- list(df_extra = 2, a = 0.5, b = 0, c = 0, lam_shape = 2)

  expected <- .log_marglike_add_Fn_r(labels_minus, clust.summaries, data,
                                      unit, try.new = FALSE, hyperg = hyperg)
  result_cpp <- as.numeric(log_marglike_add_Fn_cpp_r(
    as.integer(labels_minus), clust.summaries, data, unit,
    try_labels_in = NULL, try_new = FALSE, hyperg_list_in = hyperg))

  expect_equal(result_cpp, expected, tolerance = 1e-6)
})
