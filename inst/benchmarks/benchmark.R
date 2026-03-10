# Benchmark: ABCM (Rcpp) vs original R implementation
#
# Usage: Rscript inst/benchmarks/benchmark.R
# or source("inst/benchmarks/benchmark.R") from within R

library(ABCM)
library(Matrix)

cat("=== ABCM Benchmark: Rcpp vs Pure R ===\n\n")

# Source original R code for comparison
orig_file <- system.file("..", "..", "bcm-newcodes0719.R",
                          package = "ABCM")
if (!file.exists(orig_file)) {
  # Try looking in parent directory
  orig_file <- file.path(dirname(getwd()), "bcm-newcodes0719.R")
}
if (!file.exists(orig_file)) {
  orig_file <- "../../bcm-newcodes0719.R"
}

has_original <- file.exists(orig_file)
if (has_original) {
  # Load original R functions in a separate environment
  orig_env <- new.env(parent = globalenv())
  source(orig_file, local = orig_env)
  cat("Original R code loaded from:", orig_file, "\n")
} else {
  cat("Original R code not found. Only running ABCM benchmark.\n")
}

# Generate test data
for (n in c(10, 20, 30)) {
  J <- 30
  csizes <- rep(n %/% 3, 3)
  csizes[3] <- n - 2 * csizes[1]

  cat(sprintf("\n--- n=%d, J=%d, clusters=%s ---\n", n, J,
              paste(csizes, collapse = ",")))

  set.seed(42)
  Sigma_true <- rbcm(csizes = csizes)
  L <- chol(Sigma_true)
  data <- t(L) %*% matrix(rnorm(n * J), n, J)

  nsamp <- 50
  thin <- 5

  # Benchmark ABCM (Rcpp)
  set.seed(123)
  t1 <- system.time({
    res_cpp <- bcm(data, nsamp = nsamp, thin = thin, method = "ck",
                   nRep = 3, verbose = FALSE)
  })
  cat(sprintf("  ABCM (Rcpp): %.2f sec\n", t1["elapsed"]))

  # Benchmark original R if available
  if (has_original) {
    set.seed(123)
    t2 <- system.time({
      res_r <- orig_env$bcm(data, nsamp = nsamp, thin = thin, method = "ck",
                             nRep = 3, verbose = FALSE)
    })
    cat(sprintf("  Original R:  %.2f sec\n", t2["elapsed"]))
    cat(sprintf("  Speedup:     %.1fx\n", t2["elapsed"] / t1["elapsed"]))
  }
}

cat("\n=== Benchmark Complete ===\n")
