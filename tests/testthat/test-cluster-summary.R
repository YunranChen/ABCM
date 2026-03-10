test_that("get_clustsummary_cpp matches R get.clustsummary for various sizes", {
  set.seed(42)
  for (n in c(1, 2, 5, 10, 20)) {
    J <- 4
    y <- matrix(rnorm(n * J), n, J)
    result_cpp <- get_clustsummary_cpp_r(y)
    result_r <- .get.clustsummary_r(y)
    expect_equal(result_cpp$size, result_r$size)
    expect_equal(as.numeric(result_cpp$eta0), result_r$eta0, tolerance = 1e-10)
    expect_equal(result_cpp$etaSS, result_r$etaSS, tolerance = 1e-10)
  }
})

test_that("get_clustsummary_cpp handles singleton cluster", {
  y <- matrix(c(1.5, 2.3, -0.7), 1, 3)
  result <- get_clustsummary_cpp_r(y)
  expect_equal(result$size, 1)
  expect_equal(as.numeric(result$eta0), c(1.5, 2.3, -0.7))
  expect_equal(result$etaSS, 0.0)
})

test_that("get_clustsummary_cpp produces consistent results for n=2", {
  set.seed(123)
  y <- matrix(rnorm(6), 2, 3)
  result <- get_clustsummary_cpp_r(y)
  expect_equal(result$size, 2)
  # For n=2: eta0 = (y1+y2)/sqrt(2), etaSS = sum((y2 + (y1+y2) - 2*y1)^2 / 2)
  expected_eta0 <- colSums(y) / sqrt(2)
  expect_equal(as.numeric(result$eta0), expected_eta0, tolerance = 1e-10)
})
