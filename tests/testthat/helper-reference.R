# ============================================================
# Reference R implementations of the inner functions
# (used for parity testing against C++ implementations)
# ============================================================

# Helper to source original R functions for testing
.logsum_r <- function(x) max(x) + log(sum(exp(x - max(x))))

.logdet_r <- function(A, nugg = 1e-10) {
  diag(A) <- diag(A) * (1 + nugg)
  2 * sum(log(diag(chol(A))))
}

.Qmat_r <- function(n) {
  Qm <- matrix(1 / sqrt(n), n, n)
  if (n > 1) {
    Qm[, -1] <- sapply(1:(n - 1), function(j) {
      c(rep(1, j - 1), -j, rep(0, n - j - 1), 1) / sqrt(j + j^2)
    })
  }
  return(Qm)
}

.tQmult_r <- function(y) {
  n <- nrow(y)
  if (n == 1) {
    return(matrix(y[1, ] / sqrt(1), nrow = 1))
  }
  sy <- apply(y, 2, cumsum)
  ty <- y[n, ] + sy[-n, , drop = FALSE] - (2:n) * y[-n, , drop = FALSE]
  return(rbind(sy[n, ] / sqrt(n), ty / sqrt(1:(n - 1) + (1:(n - 1))^2)))
}

.get.clustsummary_r <- function(y) {
  n <- nrow(y)
  if (n > 1) {
    sy <- apply(y, 2, cumsum)
    ty <- outer(rep(1, n - 1), y[n, ]) + sy[-n, , drop = FALSE] -
      (2:n) * y[-n, , drop = FALSE]
    return(list(size = n, eta0 = sy[n, ] / sqrt(n),
                etaSS = sum(ty^2 / (1:(n - 1) + (1:(n - 1))^2))))
  } else {
    return(list(size = n, eta0 = y[1, ], etaSS = 0))
  }
}

.x_sub_m_r <- Vectorize(function(x, m, log = FALSE) {
  if (x < m) return(ifelse(log, -Inf, 0))
  if (m == 0) return(ifelse(log, 0, 1))
  out <- sum(log(x + 1 - (1:m)))
  if (!log) out <- exp(out)
  return(out)
}, "x")

.x_sup_m_r <- Vectorize(function(x, m, log = FALSE) {
  if (m == 0) return(ifelse(log, log(x), x))
  out <- sum(log(x - 1 + (1:m)))
  if (!log) out <- exp(out)
  return(out)
}, "x")

.logVee_r <- Vectorize(function(t, n, gamma, log.probs) {
  kmax <- length(log.probs)
  k.seq <- 1:kmax
  return(.logsum_r(.x_sub_m_r(k.seq, t, log = TRUE)
                   - .x_sup_m_r(gamma * k.seq, n, log = TRUE)
                   + log.probs))
}, "t")

# ============================================================
# Marginal likelihood reference implementations
# ============================================================

.log_marglike_Fn_r <- function(clust.summaries, hyperg) {
  csizes <- sapply(clust.summaries, `[[`, "size")
  eta0 <- sapply(clust.summaries, `[[`, "eta0")
  etaSS <- sapply(clust.summaries, `[[`, "etaSS")

  J <- nrow(eta0)
  n <- sum(csizes)
  k <- length(csizes)

  nu <- k + 1 + hyperg$df_extra
  A0 <- hyperg$df_extra * (hyperg$b * outer(sqrt(csizes), sqrt(csizes)) +
                              diag(csizes * hyperg$c + hyperg$a, k))
  nu_lams <- rep(hyperg$lam_shape + 2, k)
  A_lams <- hyperg$lam_shape * hyperg$a

  term0 <- -n * J / 2 * log(pi)
  term1 <- 0.5 * nu * .logdet_r(A0) -
           0.5 * (nu + J) * .logdet_r(A0 + crossprod(eta0))
  term2 <- CholWishart::lmvgamma((nu + J) / 2, k) -
           CholWishart::lmvgamma(nu / 2, k)
  term3 <- 0.5 * sum((nu_lams * log(A_lams) -
              (nu_lams + J * (csizes - 1)) * log(A_lams + etaSS))[csizes > 1])
  term4 <- sum((lgamma((nu_lams + J * (csizes - 1)) / 2) -
                  lgamma(nu_lams / 2))[csizes > 1])
  return(term0 + term1 + term2 + term3 + term4)
}

.log_marglike_add_Fn_r <- function(clust.labels, clust.summaries, data, unit,
                                   try.labels = NULL, try.new = TRUE, hyperg) {
  csizes <- sapply(clust.summaries, `[[`, "size")
  eta0 <- sapply(clust.summaries, `[[`, "eta0")
  etaSS <- sapply(clust.summaries, `[[`, "etaSS")

  J <- nrow(eta0)
  n <- sum(csizes) + 1
  k <- length(csizes)

  nu <- k + 1 + hyperg$df_extra
  A0 <- hyperg$df_extra * (hyperg$b * outer(sqrt(csizes), sqrt(csizes)) +
                              diag(csizes * hyperg$c + hyperg$a, k))
  nu_lams <- rep(hyperg$lam_shape + 2, k)
  A_lams <- hyperg$lam_shape * hyperg$a

  term0 <- -n * J / 2 * log(pi)
  term2 <- CholWishart::lmvgamma((nu + J) / 2, k) -
           CholWishart::lmvgamma(nu / 2, k)

  labels <- 1:k
  if (is.null(try.labels)) try.labels <- labels
  try.labels <- intersect(try.labels, labels)

  logP.exist <- sapply(try.labels, function(lab) {
    clust.labels[unit] <- lab
    res <- .get.clustsummary_r(data[clust.labels == lab, , drop = FALSE])
    csizes[lab] <- res$size
    eta0[, lab] <- res$eta0
    etaSS[lab] <- res$etaSS

    term1 <- 0.5 * nu * .logdet_r(A0) -
             0.5 * (nu + J) * .logdet_r(A0 + crossprod(eta0))
    term3 <- 0.5 * sum((nu_lams * log(A_lams) -
                (nu_lams + J * (csizes - 1)) * log(A_lams + etaSS))[csizes > 1])
    term4 <- sum((lgamma((nu_lams + J * (csizes - 1)) / 2) -
                    lgamma(nu_lams / 2))[csizes > 1])
    return(term0 + term1 + term2 + term3 + term4)
  })

  out <- logP.exist
  if (try.new) {
    k <- k + 1
    clust.labels[unit] <- k
    csizes <- c(csizes, 1)
    res <- .get.clustsummary_r(data[unit, , drop = FALSE])
    eta0 <- cbind(eta0, res$eta0)
    etaSS <- c(etaSS, res$etaSS)

    nu <- k + 1 + hyperg$df_extra
    A0 <- hyperg$df_extra * (hyperg$b * outer(sqrt(csizes), sqrt(csizes)) +
                                diag(csizes * hyperg$c + hyperg$a, k))
    nu_lams <- rep(hyperg$lam_shape + 2, k)
    A_lams <- hyperg$lam_shape * hyperg$a

    term0_new <- -n * J / 2 * log(pi)
    term1 <- 0.5 * nu * .logdet_r(A0) -
             0.5 * (nu + J) * .logdet_r(A0 + crossprod(eta0))
    term2 <- CholWishart::lmvgamma((nu + J) / 2, k) -
             CholWishart::lmvgamma(nu / 2, k)
    term3 <- 0.5 * sum((nu_lams * log(A_lams) -
                (nu_lams + J * (csizes - 1)) * log(A_lams + etaSS))[csizes > 1])
    term4 <- sum((lgamma((nu_lams + J * (csizes - 1)) / 2) -
                    lgamma(nu_lams / 2))[csizes > 1])
    out <- c(out, term0_new + term1 + term2 + term3 + term4)
  }
  return(out)
}

# ============================================================
# Posterior reference implementation
# ============================================================

.logpostFn_r <- function(clust.summaries, GAMMA, MFM = TRUE,
                         logVterms = NULL, getSigma = FALSE, hyperg) {
  csizes <- sapply(clust.summaries, `[[`, "size")
  eta0 <- sapply(clust.summaries, `[[`, "eta0")
  etaSS <- sapply(clust.summaries, `[[`, "etaSS")

  J <- nrow(eta0)
  n <- sum(csizes)
  k <- length(csizes)

  nu <- k + 1 + hyperg$df_extra
  A0 <- hyperg$df_extra * (hyperg$b * outer(sqrt(csizes), sqrt(csizes)) +
                              diag(csizes * hyperg$c + hyperg$a, k))
  nu_lams <- rep(hyperg$lam_shape + 2, k)
  A_lams <- hyperg$lam_shape * hyperg$a

  term0 <- -n * J / 2 * log(pi)
  term1 <- 0.5 * nu * .logdet_r(A0) -
           0.5 * (nu + J) * .logdet_r(A0 + crossprod(eta0))
  term2 <- CholWishart::lmvgamma((nu + J) / 2, k) -
           CholWishart::lmvgamma(nu / 2, k)
  term3 <- 0.5 * sum((nu_lams * log(A_lams) -
              (nu_lams + J * (csizes - 1)) * log(A_lams + etaSS))[csizes > 1])
  term4 <- sum((lgamma((nu_lams + J * (csizes - 1)) / 2) -
                  lgamma(nu_lams / 2))[csizes > 1])
  loglik <- term0 + term1 + term2 + term3 + term4

  if (getSigma) {
    A1 <- A0 + crossprod(eta0)
    diag(A1) <- diag(A1) * (1 + 1e-10)
    A.rb <- A1 / (nu + J - k - 1)
    A_draw <- CholWishart::rInvWishart(1, nu + J, A1)[, , 1]
    lambda.rb <- (A_lams + etaSS) / (nu_lams + (csizes - 1) * J - 2)
    lambda_draw <- 1 / rgamma(k, (nu_lams + (csizes - 1) * J) / 2,
                               (A_lams + etaSS) / 2)

    D.rb <- Matrix::.bdiag(list(
      A.rb,
      Matrix::bdiag(lapply(1:k, function(j)
        lambda.rb[j] * diag(1, csizes[j] - 1)))))
    D_draw <- Matrix::.bdiag(list(
      A_draw,
      Matrix::bdiag(lapply(1:k, function(j)
        lambda_draw[j] * diag(1, csizes[j] - 1)))))

    Qms <- lapply(csizes, .Qmat_r)
    Qinit <- Matrix::.bdiag(Qms)
    first.entries <- 1 + cumsum(c(0, csizes[-k]))
    Q <- cbind(Qinit[, first.entries], Qinit[, -first.entries])

    SIG <- Q %*% Matrix::tcrossprod(D_draw, Q)
    SIG.rb <- Q %*% Matrix::tcrossprod(D.rb, Q)
    member.pos <- unlist(lapply(clust.summaries, `[[`, "members"))
    reverse.pos <- order(member.pos)
    Sigma <- as.matrix(SIG)[reverse.pos, reverse.pos]
    Sigma.rb <- as.matrix(SIG.rb)[reverse.pos, reverse.pos]
  } else {
    Sigma <- NA
    Sigma.rb <- NA
  }

  if (MFM) {
    logp <- loglik + logVterms[k] +
      sum(sapply(csizes, function(m) .x_sup_m_r(GAMMA, m, log = TRUE)))
  } else {
    logp <- loglik + k * log(GAMMA) + sum(lgamma(csizes)) -
      sum(log(GAMMA + 1:n - 1))
  }
  return(list(logpost = logp, Sigma = Sigma, Sigma.rb = Sigma.rb))
}

# R construct_Sigma reference (deterministic, no random draws)
.construct_Sigma_r <- function(A, lambda, csizes, members_list) {
  k <- length(csizes)
  n <- sum(csizes)

  D <- Matrix::.bdiag(list(
    A,
    Matrix::bdiag(lapply(1:k, function(j)
      lambda[j] * diag(1, csizes[j] - 1)))))

  Qms <- lapply(csizes, .Qmat_r)
  Qinit <- Matrix::.bdiag(Qms)
  first.entries <- 1 + cumsum(c(0, csizes[-k]))
  Q <- cbind(Qinit[, first.entries], Qinit[, -first.entries])

  SIG <- Q %*% Matrix::tcrossprod(D, Q)
  member.pos <- unlist(members_list)
  reverse.pos <- order(member.pos)
  return(as.matrix(SIG)[reverse.pos, reverse.pos])
}
