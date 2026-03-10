#' Generate a Random Covariance Matrix from the BCM Prior
#'
#' Draws a random covariance matrix from the Block Covariance Model (BCM)
#' prior given cluster sizes and hyperparameters.
#'
#' @param csizes Integer vector of cluster sizes. The dimension of the resulting
#'   matrix is \code{sum(csizes)}.
#' @param df_extra Extra degrees of freedom for the inverse-Wishart prior.
#' @param a,b,c Hyperparameters for the A0 prior matrix.
#' @param lam_shape Shape parameter for the lambda prior.
#' @param A0 Optional prior scale matrix (k x k). If missing, constructed from
#'   other hyperparameters.
#' @param nu_lams Optional vector of shape parameters for lambda priors.
#' @param A_lams Optional vector of rate parameters for lambda priors.
#'
#' @return A symmetric positive-definite matrix of dimension \code{sum(csizes)}.
#'
#' @examples
#' Sigma <- rbcm(csizes = c(3, 4, 3))
#' image(Sigma)
#'
#' @export
rbcm <- function(csizes, df_extra = 2, a = 0.5, b = 0, c = 0, lam_shape = 2,
                 A0, nu_lams, A_lams) {
  n <- sum(csizes)
  k <- length(csizes)

  nu <- k + 1 + df_extra
  if (missing(A0)) {
    A0 <- df_extra * (b * outer(sqrt(csizes), sqrt(csizes)) +
                        diag(csizes * c + a, k))
  }
  if (missing(nu_lams)) nu_lams <- rep(lam_shape + 2, k)
  if (missing(A_lams)) A_lams <- rep(lam_shape * a, k)

  A <- solve(rWishart(1, nu, solve(A0))[, , 1])
  lambda <- rep(NA, k)
  lambda[csizes > 1] <- 1 / rgamma(sum(csizes > 1),
                                     nu_lams[csizes > 1] / 2,
                                     A_lams[csizes > 1] / 2)
  D <- Matrix::.bdiag(
    list(A,
         Matrix::bdiag(
           lapply(1:k, function(j) lambda[j] * diag(1, csizes[j] - 1)))))

  Qms <- lapply(csizes, function(n_j) {
    Qm <- matrix(1 / sqrt(n_j), n_j, n_j)
    if (n_j > 1) {
      Qm[, -1] <- sapply(1:(n_j - 1), function(j) {
        c(rep(1, j - 1), -j, rep(0, n_j - j - 1), 1) / sqrt(j + j^2)
      })
    }
    return(Qm)
  })
  Qinit <- Matrix::.bdiag(Qms)
  first.entries <- 1 + cumsum(c(0, csizes[-k]))
  Q <- cbind(Qinit[, first.entries], Qinit[, -first.entries])

  return(as.matrix(Q %*% Matrix::tcrossprod(D, Q)))
}
