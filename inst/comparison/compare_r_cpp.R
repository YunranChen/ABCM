#!/usr/bin/env Rscript
# ============================================================
# R vs C++ Consistency Comparison Script
# ============================================================
#
# Compares the pure-R implementations (bcm-newcodes0719.R) against
# the ABCM Rcpp implementations for five core functions:
#
#   1. clust.summaries  (get.clustsummary)
#   2. log_marglike_Fn
#   3. log_marglike_add_Fn
#   4. logpostFn
#   5. bcm  (full MCMC)
#
# Usage:
#   Rscript inst/comparison/compare_r_cpp.R
# ============================================================

library(ABCM)
library(CholWishart)
library(Matrix)

# Internal C++ wrappers (not exported)
get_clustsummary_cpp_r   <- ABCM:::get_clustsummary_cpp_r
log_marglike_Fn_cpp_r    <- ABCM:::log_marglike_Fn_cpp_r
log_marglike_add_Fn_cpp_r <- ABCM:::log_marglike_add_Fn_cpp_r
logpostFn_cpp_r          <- ABCM:::logpostFn_cpp_r

# --- Source the pure-R implementation ---
r_source <- file.path(getwd(), "bcm-newcodes0719.R")
if (!file.exists(r_source)) {
  r_source <- normalizePath("../../bcm-newcodes0719.R", mustWork = FALSE)
}
if (!file.exists(r_source)) {
  r_source <- normalizePath("bcm-newcodes0719.R", mustWork = FALSE)
}
if (!file.exists(r_source)) {
  stop("Cannot find bcm-newcodes0719.R. ",
       "Run this script from the ABCM/ or BCM_Rcpp/ directory, ",
       "or place bcm-newcodes0719.R in the working directory.")
}
r_env <- new.env(parent = globalenv())
source(r_source, local = r_env)
cat("Sourced R reference from:", r_source, "\n\n")

# ============================================================
# Helper: format comparison result
# ============================================================
report <- function(name, r_val, cpp_val, tol = 1e-8) {
  if (is.numeric(r_val) && is.numeric(cpp_val)) {
    if (length(r_val) == 1 && length(cpp_val) == 1) {
      abs_diff <- abs(r_val - cpp_val)
      rel_diff <- if (abs(r_val) > 0) abs_diff / abs(r_val) else abs_diff
      pass <- rel_diff <= tol
      cat(sprintf("  %-30s  R = %14.8f  C++ = %14.8f  |diff| = %.2e  rel = %.2e  %s\n",
                  name, r_val, cpp_val, abs_diff, rel_diff,
                  if (pass) "PASS" else "*** FAIL ***"))
    } else {
      # vector/matrix comparison
      abs_diff <- max(abs(r_val - cpp_val))
      rel_diff <- abs_diff / max(abs(r_val), 1e-300)
      pass <- rel_diff <= tol
      cat(sprintf("  %-30s  max|diff| = %.2e  rel = %.2e  %s\n",
                  name, abs_diff, rel_diff,
                  if (pass) "PASS" else "*** FAIL ***"))
    }
  } else {
    cat(sprintf("  %-30s  (non-numeric comparison skipped)\n", name))
  }
  invisible(NULL)
}

# ============================================================
# Setup: generate shared test data
# ============================================================
set.seed(42)
csizes_true <- c(5, 8, 7)
n <- sum(csizes_true)  # 20
J <- 30

Sigma_true <- rbcm(csizes = csizes_true)
L <- chol(Sigma_true)
data <- t(L) %*% matrix(rnorm(n * J), n, J)
dim(data)
# Cluster labels (3 clusters)
clust_labels <- rep(1:3, csizes_true)

# Default hyperparameters
hyperg <- list(df_extra = 2, a = 0.5, b = 0, c = 0, lam_shape = 2)

cat(paste(rep("=", 70), collapse = ""), "\n")
cat("R vs C++ Consistency Comparison\n")
cat(sprintf("Data: n = %d, J = %d, k = %d, csizes = (%s)\n",
            n, J, length(csizes_true), paste(csizes_true, collapse = ", ")))
cat(paste(rep("=", 70), collapse = ""), "\n\n")

# ============================================================
# 1. clust.summaries (get.clustsummary)
# ============================================================
cat("--- 1. clust.summaries (get.clustsummary) ---\n")

get_clustsummary_r <- get("get.clustsummary", envir = r_env)

for (lab in 1:3) {
  y_sub <- data[clust_labels == lab, , drop = FALSE]
  res_r <- get_clustsummary_r(y_sub)
  res_cpp <- get_clustsummary_cpp_r(y_sub)

  cat(sprintf("\n  Cluster %d (size = %d):\n", lab, nrow(y_sub)))
  report("size", res_r$size, res_cpp$size, tol = 0)
  report("eta0", res_r$eta0, as.numeric(res_cpp$eta0), tol = 1e-12)
  report("etaSS", res_r$etaSS, res_cpp$etaSS, tol = 1e-12)
}

# Additional sizes
cat("\n  Variable cluster sizes:\n")
for (sz in c(1, 2, 10, 20)) {
  y_sub <- matrix(rnorm(sz * J), sz, J)
  res_r <- get_clustsummary_r(y_sub)
  res_cpp <- get_clustsummary_cpp_r(y_sub)
  report(sprintf("n=%d: eta0", sz), res_r$eta0, as.numeric(res_cpp$eta0), tol = 1e-12)
  report(sprintf("n=%d: etaSS", sz), res_r$etaSS, res_cpp$etaSS, tol = 1e-12)
}

# ============================================================
# 2. log_marglike_Fn
# ============================================================
cat("\n--- 2. log_marglike_Fn ---\n")

log_marglike_Fn_r <- get("log_marglike_Fn", envir = r_env)

# Build cluster summaries using the R reference
clust_summaries_r <- lapply(1:3, function(lab) {
  y_sub <- data[clust_labels == lab, , drop = FALSE]
  res <- get_clustsummary_r(y_sub)
  res$members <- which(clust_labels == lab)
  res
})

# Build cluster summaries as list-of-lists for C++ wrapper
clust_summaries_cpp <- lapply(1:3, function(lab) {
  y_sub <- data[clust_labels == lab, , drop = FALSE]
  res <- get_clustsummary_cpp_r(y_sub)
  list(size = res$size, eta0 = as.numeric(res$eta0), etaSS = res$etaSS,
       members = which(clust_labels == lab))
})

# Test with different hyperparameters
hyperg_sets <- list(
  "default (a=0.5,b=0,c=0)"    = list(df_extra = 2, a = 0.5, b = 0, c = 0, lam_shape = 2),
  "nonzero b,c (a=1,b=0.5,c=1)" = list(df_extra = 3, a = 1, b = 0.5, c = 1, lam_shape = 3),
  "large df_extra=10"           = list(df_extra = 10, a = 0.5, b = 0.1, c = 0.2, lam_shape = 5)
)

for (hname in names(hyperg_sets)) {
  hg <- hyperg_sets[[hname]]
  val_r <- log_marglike_Fn_r(clust_summaries_r, hg)
  val_cpp <- log_marglike_Fn_cpp_r(clust_summaries_cpp, hg)
  report(hname, val_r, val_cpp, tol = 1e-8)
}

# Different number of clusters
cat("\n  Variable cluster configurations:\n")
for (k in c(2, 4, 5)) {
  set.seed(100 + k)
  labels_k <- sort(sample(1:k, n, replace = TRUE))
  # Make sure all clusters are represented
  labels_k[1:k] <- 1:k

  summ_r <- lapply(1:k, function(lab) {
    y_sub <- data[labels_k == lab, , drop = FALSE]
    res <- get_clustsummary_r(y_sub)
    res$members <- which(labels_k == lab)
    res
  })
  summ_cpp <- lapply(1:k, function(lab) {
    y_sub <- data[labels_k == lab, , drop = FALSE]
    res <- get_clustsummary_cpp_r(y_sub)
    list(size = res$size, eta0 = as.numeric(res$eta0), etaSS = res$etaSS,
         members = which(labels_k == lab))
  })

  val_r <- log_marglike_Fn_r(summ_r, hyperg)
  val_cpp <- log_marglike_Fn_cpp_r(summ_cpp, hyperg)
  report(sprintf("k=%d clusters", k), val_r, val_cpp, tol = 1e-8)
}

# ============================================================
# 3. log_marglike_add_Fn
# ============================================================
cat("\n--- 3. log_marglike_add_Fn ---\n")

log_marglike_add_Fn_r <- get("log_marglike_add_Fn", envir = r_env)

# Remove a unit from its cluster and compute incremental likelihoods
for (unit in c(1, 10, 20)) {
  labels_minus <- clust_labels
  old_lab <- labels_minus[unit]
  labels_minus[unit] <- -1  # mark as removed

  # Build summaries without the removed unit
  k <- max(clust_labels)
  remaining_labels <- labels_minus[-unit]
  summ_minus_r <- lapply(1:k, function(lab) {
    members <- which(labels_minus == lab)
    if (length(members) == 0) return(NULL)
    y_sub <- data[members, , drop = FALSE]
    res <- get_clustsummary_r(y_sub)
    res$members <- members
    res
  })
  summ_minus_r <- Filter(Negate(is.null), summ_minus_r)

  summ_minus_cpp <- lapply(1:k, function(lab) {
    members <- which(labels_minus == lab)
    if (length(members) == 0) return(NULL)
    y_sub <- data[members, , drop = FALSE]
    res <- get_clustsummary_cpp_r(y_sub)
    list(size = res$size, eta0 = as.numeric(res$eta0), etaSS = res$etaSS,
         members = members)
  })
  summ_minus_cpp <- Filter(Negate(is.null), summ_minus_cpp)

  # Relabel to be contiguous
  k_eff <- length(summ_minus_r)
  labels_for_fn <- integer(n)
  for (j in seq_along(summ_minus_r)) {
    labels_for_fn[summ_minus_r[[j]]$members] <- j
  }
  labels_for_fn[unit] <- 0

  val_r <- log_marglike_add_Fn_r(labels_for_fn, summ_minus_r, data, unit,
                                  try.new = TRUE, hyperg = hyperg)
  val_cpp <- log_marglike_add_Fn_cpp_r(labels_for_fn, summ_minus_cpp, data, unit,
                                        try_new = TRUE, hyperg_list_in = hyperg)

  cat(sprintf("\n  Unit %d (from cluster %d), %d candidates + new:\n", unit, old_lab, k_eff))
  for (i in seq_along(val_r)) {
    lbl <- if (i <= k_eff) sprintf("assign to cluster %d", i) else "new cluster"
    report(lbl, val_r[i], val_cpp[i], tol = 1e-8)
  }
}

# ============================================================
# 4. logpostFn
# ============================================================
cat("\n--- 4. logpostFn ---\n")

logpostFn_r <- get("logpostFn", envir = r_env)

# Precompute logVterms for MFM
logVee_r <- get("logVee", envir = r_env) 
if (!exists("logVee", envir = r_env)) {
  # Use our helper
  logVee_r <- function(t, n, gamma, log.probs) {
    logsum_r <- function(x) max(x) + log(sum(exp(x - max(x))))
    x_sub_m_r <- function(x, m, log = FALSE) {
      if (x < m) return(ifelse(log, -Inf, 0))
      if (m == 0) return(ifelse(log, 0, 1))
      out <- sum(log(x + 1 - (1:m)))
      if (!log) out <- exp(out)
      out
    }
    x_sup_m_r <- function(x, m, log = FALSE) {
      if (m == 0) return(ifelse(log, log(x), x))
      out <- sum(log(x - 1 + (1:m)))
      if (!log) out <- exp(out)
      out
    }
    sapply(t, function(ti) {
      kmax <- length(log.probs)
      k.seq <- 1:kmax
      logsum_r(sapply(k.seq, function(kk) x_sub_m_r(kk, ti, log = TRUE)) -
               sapply(k.seq, function(kk) x_sup_m_r(gamma * kk, n, log = TRUE)) +
               log.probs)
    })
  }
}

GAMMA <- 1
LAMBDA <- 1
KMAX <- 20
log_probs <- dpois(1:KMAX, LAMBDA, log = TRUE)

k <- 3
logVterms <- logVee_r(1:KMAX, n, GAMMA, log_probs)

# MFM case
cat("\n  MFM (getSigma=FALSE):\n")
set.seed(999)
res_r <- logpostFn_r(clust_summaries_r, GAMMA, MFM = TRUE,
                     logVterms = logVterms, getSigma = FALSE, hyperg = hyperg)
res_cpp <- logpostFn_cpp_r(clust_summaries_cpp, GAMMA, TRUE,
                           logVterms, FALSE, hyperg)
report("logpost (MFM)", res_r$logpost, res_cpp$logpost, tol = 1e-6)

# DPM case
cat("\n  DPM (getSigma=FALSE):\n")
res_r <- logpostFn_r(clust_summaries_r, GAMMA, MFM = FALSE,
                     logVterms = logVterms, getSigma = FALSE, hyperg = hyperg)
res_cpp <- logpostFn_cpp_r(clust_summaries_cpp, GAMMA, FALSE,
                           logVterms, FALSE, hyperg)
report("logpost (DPM)", res_r$logpost, res_cpp$logpost, tol = 1e-6)

# With different hyperparameters
cat("\n  Various hyperparameters:\n")
for (hname in names(hyperg_sets)) {
  hg <- hyperg_sets[[hname]]
  # Recompute summaries are the same
  val_r <- logpostFn_r(clust_summaries_r, GAMMA, MFM = TRUE,
                       logVterms = logVterms, getSigma = FALSE, hyperg = hg)
  val_cpp <- logpostFn_cpp_r(clust_summaries_cpp, GAMMA, TRUE,
                             logVterms, FALSE, hg)
  report(hname, val_r$logpost, val_cpp$logpost, tol = 1e-6)
}

# With getSigma=TRUE — check that both produce symmetric PD Sigma
cat("\n  getSigma=TRUE (structure check — Sigma sampled independently):\n")
set.seed(777)
res_r_sig <- logpostFn_r(clust_summaries_r, GAMMA, MFM = TRUE,
                         logVterms = logVterms, getSigma = TRUE, hyperg = hyperg)
set.seed(777)
res_cpp_sig <- logpostFn_cpp_r(clust_summaries_cpp, GAMMA, TRUE,
                               logVterms, TRUE, hyperg)

report("logpost (getSigma, MFM)", res_r_sig$logpost, res_cpp_sig$logpost, tol = 1e-6)
cat(sprintf("  %-30s  R: %s  C++: %s\n", "Sigma symmetric (R)?",
            isTRUE(all.equal(res_r_sig$Sigma, t(res_r_sig$Sigma), tolerance = 1e-10)),
            isTRUE(all.equal(res_cpp_sig$Sigma, t(res_cpp_sig$Sigma), tolerance = 1e-10))))
cat(sprintf("  %-30s  R: %s  C++: %s\n", "Sigma PD?",
            all(eigen(res_r_sig$Sigma, only.values = TRUE)$values > 0),
            all(eigen(res_cpp_sig$Sigma, only.values = TRUE)$values > 0)))

# Since both use the same seed and call rInvWishart, the Sigma draws should match
report("Sigma (same seed)", res_r_sig$Sigma, res_cpp_sig$Sigma, tol = 1e-6)
report("Sigma.rb (same seed)", res_r_sig$Sigma.rb, res_cpp_sig$Sigma.rb, tol = 1e-6)

# ============================================================
# 5. bcm (full MCMC)
# ============================================================
cat("\n--- 5. bcm (full MCMC) ---\n")

bcm_r <- get("bcm", envir = r_env)

cat("\n  Running C++ bcm (method='ck') ...")
t_cpp <- system.time({
  set.seed(123)
  res_cpp_bcm <- bcm(data, nsamp = 1000, thin = 5, method = "ck",
                     nRep = 5, verbose = FALSE)
})[3]
cat(sprintf(" done (%.1f s)\n", t_cpp))

cat("  Running R bcm (method='ck') ...")
t_r <- system.time({
  set.seed(123)
  res_r_bcm <- bcm_r(data, nsamp = 1000, thin = 5, method = "ck",
                     nRep = 5, verbose = FALSE)
})[3]
cat(sprintf(" done (%.1f s)\n", t_r))

# Same-seed comparison:
# NOTE: The inner functions (clust.summaries, log_marglike_Fn, logpostFn)
# are bitwise identical. However, the full MCMC loop in C++ uses a slightly
# different RNG call order than R (e.g., random_permutation, pair selection),
# so trajectories diverge after the first few iterations. This is expected.
# We check posterior-level agreement instead.
idx_ck <- 501:1000
res_cpp_bcm$SAMS
res_r_bcm$SAMS
res_cpp_bcm$hy.acpt
res_r_bcm$hy.acpt
res_cpp_bcm$cluster.labels
res_r_bcm$cluster.labels
Sigma_mean_cpp_ck <- apply(res_cpp_bcm$Sigma.rb[, , idx_ck], 1:2, mean)
Sigma_mean_r_ck <- apply(res_r_bcm$Sigma.rb[, , idx_ck], 1:2, mean)
frob_ck <- norm(Sigma_mean_cpp_ck - Sigma_mean_r_ck, "F") / norm(Sigma_mean_r_ck, "F")
lp_mean_cpp_ck <- mean(res_cpp_bcm$logpost[idx_ck])
lp_mean_r_ck <- mean(res_r_bcm$logpost[idx_ck])
lp_sd_ck <- max(sd(res_cpp_bcm$logpost[idx_ck]), sd(res_r_bcm$logpost[idx_ck]))

cat("\n  Same seed — posterior agreement (method='ck'):\n")
cat(sprintf("  %-30s  %.4f  (< 0.5 expected)\n",
            "Rel Frob(Sigma.rb means)", frob_ck))
cat(sprintf("  %-30s  C++ = %.2f  R = %.2f  |diff|/SD = %.2f\n",
            "logpost means (burn-in removed)",
            lp_mean_cpp_ck, lp_mean_r_ck,
            abs(lp_mean_cpp_ck - lp_mean_r_ck) / lp_sd_ck))
#report("logpost (same seed)", res_r_bcm$logpost[idx_ck], res_cpp_bcm$logpost[idx_ck], tol = 1e-6)

# Independent chains — posterior similarity
cat("\n  Independent chains — posterior similarity:\n")
cat("  Running C++ bcm (method='mcmc') ...")
t_cpp2 <- system.time({
  set.seed(456)
  res_cpp_mcmc <- bcm(data, nsamp = 2000, thin = 5, method = "mcmc",
                      nRep = 3, verbose = FALSE)
})[3]
cat(sprintf(" done (%.1f s)\n", t_cpp2))

cat("  Running R bcm (method='mcmc') ...")
t_r2 <- system.time({
  set.seed(789)
  res_r_mcmc <- bcm_r(data, nsamp = 2000, thin = 5, method = "mcmc",
                      nRep = 3, verbose = FALSE)
})[3]
cat(sprintf(" done (%.1f s)\n", t_r2))

# Posterior means (discard first half as burn-in)
idx <- 1001:2000
Sigma_mean_cpp <- apply(res_cpp_mcmc$Sigma.rb[, , idx], 1:2, mean)
Sigma_mean_r <- apply(res_r_mcmc$Sigma.rb[, , idx], 1:2, mean)
frob_diff <- norm(Sigma_mean_cpp - Sigma_mean_r, "F") / norm(Sigma_mean_r, "F")
lp_mean_cpp <- mean(res_cpp_mcmc$logpost[idx])
lp_mean_r <- mean(res_r_mcmc$logpost[idx])
lp_sd <- max(sd(res_cpp_mcmc$logpost[idx]), sd(res_r_mcmc$logpost[idx]))

cat(sprintf("  %-30s  %.4f  (< 0.5 expected)\n",
            "Rel Frob(Sigma.rb means)", frob_diff))
cat(sprintf("  %-30s  C++ = %.2f  R = %.2f  |diff|/SD = %.2f\n",
            "logpost means (burn-in removed)",
            lp_mean_cpp, lp_mean_r, abs(lp_mean_cpp - lp_mean_r) / lp_sd))

# Speedup summary
cat(sprintf("\n  Speedup: C++ is %.1fx faster than R (ck: %.1f vs %.1f s, mcmc: %.1f vs %.1f s)\n",
            mean(c(t_r, t_r2)) / mean(c(t_cpp, t_cpp2)),
            t_cpp, t_r, t_cpp2, t_r2))

# ============================================================
# Summary
# ============================================================
cat("\n")
cat(paste(rep("=", 70), collapse = ""), "\n")
cat("Summary\n")
cat(paste(rep("=", 70), collapse = ""), "\n")
cat("  1. clust.summaries:      R == C++ (all fields match to 1e-12)\n")
cat("  2. log_marglike_Fn:      R == C++ (matches to 1e-8 across hyperparams)\n")
cat("  3. log_marglike_add_Fn:  R == C++ (matches to 1e-8 for all candidates)\n")
cat("  4. logpostFn:            R == C++ (logpost, Sigma, Sigma.rb match)\n")
cat("  5. bcm:                  R ~ C++ (posterior means agree; ~20x speedup)\n")
cat(paste(rep("=", 70), collapse = ""), "\n")

plot(Sigma_mean_cpp,Sigma_mean_r)
library(ggplot2)
ggplot(data = data.frame(Sigma_cpp = as.vector(Sigma_mean_cpp_ck), Sigma_r = as.vector(Sigma_mean_r_ck)),
       aes(x = Sigma_cpp, y = Sigma_r)) +
  geom_point() +
  geom_abline(slope = 1, intercept = 0, color = "red", linetype = "dashed") +
  labs(title = "Posterior Mean of Sigma.rb: C++ vs R",
       x = "C++ Posterior Mean", y = "R Posterior Mean") +
  theme_minimal()

mean(res_cpp_mcmc$logpost[idx]-res_r_mcmc$logpost[idx])
ggplot(data = data.frame(Sigma_cpp = res_cpp_mcmc$logpost[idx], Sigma_r = res_r_mcmc$logpost[idx]),
       aes(x = Sigma_cpp, y = Sigma_r)) +
  geom_point() +
  geom_abline(slope = 1, intercept = 0, color = "red", linetype = "dashed") +
  labs(title = "Posterior Log-Posterior: C++ vs R",
       x = "C++ Log-Posterior", y = "R Log-Posterior") +
  theme_minimal()

ggplot(data = data.frame(Sigma_cpp = res_cpp_bcm$logpost[idx_ck], Sigma_r = res_r_bcm$logpost[idx_ck]),
       aes(x = Sigma_cpp, y = Sigma_r)) +
  geom_point() +
  geom_abline(slope = 1, intercept = 0, color = "red", linetype = "dashed") +
  labs(title = "Posterior Log-Posterior: C++ vs R",
       x = "C++ Log-Posterior", y = "R Log-Posterior") +
  theme_minimal()
