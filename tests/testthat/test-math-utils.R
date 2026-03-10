test_that("logsum_cpp matches R logsum", {
  x <- c(-100, -50, -10, 0, 5)
  expect_equal(logsum_cpp_r(x), .logsum_r(x), tolerance = 1e-12)

  x2 <- rnorm(20)
  expect_equal(logsum_cpp_r(x2), .logsum_r(x2), tolerance = 1e-12)
})

test_that("logdet_cpp matches R logdet", {
  set.seed(1)
  for (p in c(2, 5, 10)) {
    W <- rWishart(1, p + 2, diag(p))[, , 1]
    expect_equal(logdet_cpp_r(W), .logdet_r(W), tolerance = 1e-8)
  }
})

test_that("lmvgamma_cpp matches CholWishart::lmvgamma", {
  skip_if_not_installed("CholWishart")
  for (a in c(3.5, 5.0, 10.0)) {
    for (p in c(2, 5, 8)) {
      expect_equal(lmvgamma_cpp_r(a, p),
                   as.numeric(CholWishart::lmvgamma(a, p)),
                   tolerance = 1e-12)
    }
  }
})

test_that("Qmat_cpp matches R Qmat", {
  for (n in c(1, 2, 5, 10)) {
    Q_cpp <- Qmat_cpp_r(n)
    Q_r <- .Qmat_r(n)
    expect_equal(Q_cpp, Q_r, tolerance = 1e-12)
    # Verify orthogonality
    expect_equal(crossprod(Q_cpp), diag(n), tolerance = 1e-12)
  }
})

test_that("tQmult_cpp matches Q' * y (ground truth)", {
  set.seed(2)
  for (n in c(1, 2, 5, 10)) {
    J <- 3
    y <- matrix(rnorm(n * J), n, J)
    result_cpp <- tQmult_cpp_r(y)
    # Ground truth: Q' %*% y
    Q <- .Qmat_r(n)
    expected <- crossprod(Q, y)
    expect_equal(result_cpp, expected, tolerance = 1e-10)
  }
})

test_that("x_sub_m_cpp matches R x_sub_m", {
  # Normal cases
  expect_equal(x_sub_m_cpp_r(5, 3, FALSE), .x_sub_m_r(5, 3, log = FALSE))
  expect_equal(x_sub_m_cpp_r(5, 3, TRUE), .x_sub_m_r(5, 3, log = TRUE),
               tolerance = 1e-12)
  # Edge cases
  expect_equal(x_sub_m_cpp_r(2, 0, FALSE), .x_sub_m_r(2, 0, log = FALSE))
  expect_equal(x_sub_m_cpp_r(2, 5, FALSE), .x_sub_m_r(2, 5, log = FALSE))
  expect_equal(x_sub_m_cpp_r(10, 1, TRUE), .x_sub_m_r(10, 1, log = TRUE),
               tolerance = 1e-12)
})

test_that("x_sup_m_cpp matches R x_sup_m", {
  expect_equal(x_sup_m_cpp_r(1.5, 3, FALSE), .x_sup_m_r(1.5, 3, log = FALSE),
               tolerance = 1e-10)
  expect_equal(x_sup_m_cpp_r(1.5, 3, TRUE), .x_sup_m_r(1.5, 3, log = TRUE),
               tolerance = 1e-10)
  expect_equal(x_sup_m_cpp_r(2.0, 0, FALSE), .x_sup_m_r(2.0, 0, log = FALSE))
})

test_that("logVee_cpp matches R logVee", {
  gamma <- 1.0
  n <- 10
  lambda <- 1.0
  k_up <- 15
  log_probs <- dpois(0:k_up, lambda, log = TRUE)

  t_vec <- 1:n
  result_cpp <- as.numeric(logVee_cpp_r(as.integer(t_vec), n, gamma, log_probs))
  result_r <- as.numeric(.logVee_r(t_vec, n, gamma, log_probs))
  expect_equal(result_cpp, result_r, tolerance = 1e-8)
})
