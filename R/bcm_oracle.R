#' Oracle BCM Estimator with Known Cluster Labels
#'
#' Computes a point estimate of the covariance matrix given known cluster
#' labels. Supports MLE, CK (weakly informative), and data-adaptive estimation.
#'
#' @param y Numeric matrix where rows are variables and columns are replicates.
#' @param clust.labels Integer vector of cluster labels.
#' @param method One of \code{"mle"}, \code{"ck"}, or \code{"learn"}.
#'
#' @return A symmetric positive-definite covariance matrix estimate.
#'
#' @examples
#' \dontrun{
#' Sigma_true <- rbcm(csizes = c(3, 4, 3))
#' data <- t(MASS::mvrnorm(50, rep(0, 10), Sigma_true))
#' Sigma_hat <- bcm.oracle(data, clust.labels = rep(1:3, c(3, 4, 3)))
#' }
#'
#' @export
bcm.oracle <- function(y, clust.labels, method = c("mle", "ck", "learn")[1]) {
  method <- match.arg(method, c("mle", "ck", "learn"))
  clust.labels <- as.integer(as.factor(clust.labels))
  nclust <- max(clust.labels)
  labels <- 1:nclust

  # Helper functions (internal)
  .Qmat <- function(n) {
    Qm <- matrix(1 / sqrt(n), n, n)
    if (n > 1) {
      Qm[, -1] <- sapply(1:(n - 1), function(j) {
        c(rep(1, j - 1), -j, rep(0, n - j - 1), 1) / sqrt(j + j^2)
      })
    }
    return(Qm)
  }

  .get.clustsummary <- function(yy) {
    nn <- nrow(yy)
    if (nn > 1) {
      sy <- apply(yy, 2, cumsum)
      ty <- outer(rep(1, nn - 1), yy[nn, ]) + sy[-nn, , drop = FALSE] -
        (2:nn) * yy[-nn, , drop = FALSE]
      return(list(size = nn, eta0 = sy[nn, ] / sqrt(nn),
                  etaSS = sum(ty^2 / (1:(nn - 1) + (1:(nn - 1))^2))))
    } else {
      return(list(size = nn, eta0 = yy[1, ], etaSS = 0))
    }
  }

  clust.summaries <- lapply(1:nclust, function(lab) {
    members <- clust.labels == lab
    res <- .get.clustsummary(y[members, , drop = FALSE])
    res$members <- which(members)
    return(res)
  })

  csizes <- sapply(clust.summaries, `[[`, "size")
  eta0 <- sapply(clust.summaries, `[[`, "eta0")
  etaSS <- sapply(clust.summaries, `[[`, "etaSS")
  J <- nrow(eta0)
  n <- sum(csizes)
  k <- length(csizes)

  if (method == "mle") {
    nu <- k + 2
    A0 <- crossprod(eta0) / J
    nu_lams <- csizes + 1
    A_lams <- etaSS / J
  } else if (method == "learn") {
    # Use logpostFn via C++ for the objective
    .logpostFn_r <- function(clust.sums, GAMMA, MFM, getSigma, hyperg) {
      # Thin wrapper that calls the C++ marginal likelihood
      log_marglike_Fn_cpp_r(clust.sums, hyperg)
    }
    obj.fn <- function(par) {
      par <- pmax(-10, pmin(par, 10))
      hyperg <- list(df_extra = 2 + exp(-par[4]), a = exp(par[1]),
                     b = exp(par[2]), c = exp(par[3]),
                     lam_shape = 2 + exp(-par[5]))
      # Compute log marginal likelihood
      ll <- log_marglike_Fn_cpp_r(clust.summaries, hyperg)
      return(-ll
             - dgamma(exp(par[1]), shape = 2, rate = 4, log = TRUE) - par[1]
             - dgamma(exp(par[2]), shape = 1, rate = 10, log = TRUE) - par[2]
             - dgamma(exp(par[3]), shape = 1, rate = 10, log = TRUE) - par[3]
             - dt(exp(par[4]), df = 1, log = TRUE) - par[4]
             - dt(exp(par[5]), df = 1, log = TRUE) - par[5])
    }
    oo <- optim(rep(0, 5), obj.fn, method = "BFGS")
    hyperg <- list(df_extra = 2 + exp(-oo$par[4]), a = exp(oo$par[1]),
                   b = exp(oo$par[2]), c = exp(oo$par[3]),
                   lam_shape = 2 + exp(-oo$par[5]))
    nu <- k + 1 + hyperg$df_extra
    A0 <- hyperg$df_extra * (hyperg$b * outer(sqrt(csizes), sqrt(csizes)) +
                               diag(csizes * hyperg$c + hyperg$a, k))
    nu_lams <- rep(hyperg$lam_shape + 2, k)
    A_lams <- hyperg$lam_shape * hyperg$a
  } else {
    # "ck"
    nu <- k + 3
    A0 <- diag(1, k)
    nu_lams <- rep(4, k)
    A_lams <- rep(1, k)
  }

  A1 <- A0 + crossprod(eta0)
  A <- A1 / (nu + J - k - 1)
  lambda <- (A_lams + etaSS) / (nu_lams + (csizes - 1) * J - 2)

  D <- Matrix::.bdiag(
    list(A,
         Matrix::bdiag(
           lapply(1:k, function(j) lambda[j] * diag(1, csizes[j] - 1)))))

  Qms <- lapply(csizes, .Qmat)
  Qinit <- Matrix::.bdiag(Qms)
  first.entries <- 1 + cumsum(c(0, csizes[-k]))
  Q <- cbind(Qinit[, first.entries], Qinit[, -first.entries])

  SIG <- Q %*% Matrix::tcrossprod(D, Q)
  member.pos <- unlist(lapply(clust.summaries, `[[`, "members"))
  reverse.pos <- order(member.pos)
  Sigma <- as.matrix(SIG)[reverse.pos, reverse.pos]
  return(Sigma)
}
