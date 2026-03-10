#' Block Covariance Model MCMC Sampler
#'
#' Fits a Block Covariance Model (BCM) to data using Sequentially Allocated
#' Merge-Split (SAMS) sampling and Gibbs updates. Supports both Mixture of
#' Finite Mixtures (MFM) and Dirichlet Process Mixture (DPM) priors.
#'
#' @param data Numeric matrix where rows are variables (units) and columns are
#'   replicates.
#' @param nsamp Number of posterior draws to accumulate (default 1000).
#' @param thin Thinning interval between successive draws (default 10).
#' @param clust.labels Integer vector giving initial cluster labels. If NULL,
#'   randomly initialized with approximately 5 clusters.
#' @param hyper Named list of hyperparameters: \code{GAMMA} (precision),
#'   \code{LAMBDA} (Poisson rate for number of clusters), \code{KMAX}
#'   (maximum number of clusters). Defaults: \code{list(GAMMA=1, LAMBDA=1,
#'   KMAX=Inf)}.
#' @param method One of \code{"ck"} (fixed hyperparameters), \code{"opt"}
#'   (optimize hyperparameters via BFGS each iteration), or \code{"mcmc"}
#'   (Metropolis-Hastings on hyperparameters).
#' @param df_extra Extra degrees of freedom for the inverse-Wishart prior.
#' @param a,b,c Hyperparameters for the A0 prior matrix.
#' @param lam_shape Shape parameter for the lambda prior.
#' @param nRep Number of SAMS split/merge proposals per thinning iteration,
#'   also controls the number of Gibbs scan units.
#' @param nu Parameter for non-uniform pair selection in SAMS (Beta(nu,nu)).
#' @param temp Temperature for tempering in SAMS. \code{temp=1} is standard.
#' @param MFM Logical; if TRUE uses MFM prior, if FALSE uses DPM prior.
#' @param verbose Logical or integer controlling progress output.
#'   \code{FALSE}/\code{0}: silent. \code{TRUE}/\code{1}: progress bar.
#'   \code{>=2}: progress bar plus periodic diagnostics (hyperparameters,
#'   cluster sizes); higher values give more frequent detail.
#'
#' @return A list with components:
#'   \describe{
#'     \item{logpost}{Vector of log-posterior values for each MCMC sample.}
#'     \item{cluster.labels}{Matrix (n x nsamp) of cluster label draws.}
#'     \item{Sigma}{3D array (n x n x nsamp) of covariance matrix draws.}
#'     \item{Sigma.rb}{3D array of Rao-Blackwellized covariance estimates.}
#'     \item{par.hy}{Matrix (5 x nsamp) of hyperparameter draws.}
#'     \item{SAMS}{Acceptance rate of SAMS proposals.}
#'     \item{hy.acpt}{Acceptance rate of hyperparameter MH proposals.}
#'     \item{co.clust}{Matrix of posterior co-clustering probabilities.}
#'     \item{runtime}{Elapsed time in seconds.}
#'   }
#'
#' @examples
#' \dontrun{
#' # Generate data from a block covariance structure
#' Sigma_true <- rbcm(csizes = c(3, 4, 3))
#' data <- t(MASS::mvrnorm(50, rep(0, 10), Sigma_true))
#' result <- bcm(data, nsamp = 100, thin = 5, verbose = TRUE)
#' mymatplot(apply(result$Sigma, 1:2, mean))
#' }
#'
#' @export
bcm <- function(data, nsamp = 1000, thin = 10, clust.labels = NULL,
                hyper = list(GAMMA = 1, LAMBDA = 1, KMAX = Inf),
                method = c("ck", "opt", "mcmc")[1],
                df_extra = 2, a = 0.5, b = 0, c = 0, lam_shape = 2,
                nRep = 5, nu = 1.5, temp = 1, MFM = TRUE, verbose = FALSE,
                debug = FALSE) {

  startTime <- Sys.time()

  # Validate inputs
  if (!is.matrix(data) || !is.numeric(data)) {
    stop("'data' must be a numeric matrix")
  }
  method <- match.arg(method, c("ck", "opt", "mcmc"))

  # Fill in default hyperparameters
  hyper.default <- list(GAMMA = 1, LAMBDA = 1, KMAX = Inf)
  for (vn in names(hyper.default)) {
    if (is.null(hyper[[vn]])) hyper[[vn]] <- hyper.default[[vn]]
  }

  verbose_int <- as.integer(if (is.logical(verbose)) {
    ifelse(verbose, 1L, 0L)
  } else {
    verbose
  })

  # Call C++ MCMC
  result <- bcm_mcmc_cpp(
    data = data,
    nsamp = as.integer(nsamp),
    thin = as.integer(thin),
    clust_labels_in = if (!is.null(clust.labels)) as.integer(clust.labels) else NULL,
    GAMMA = hyper$GAMMA,
    LAMBDA = hyper$LAMBDA,
    KMAX_in = hyper$KMAX,
    method = method,
    df_extra = df_extra,
    a_init = a,
    b_init = b,
    c_init = c,
    lam_shape = lam_shape,
    nRep = as.integer(nRep),
    nu = nu,
    temp = temp,
    MFM = MFM,
    verbose = verbose_int,
    debug = debug
  )

  endTime <- Sys.time()
  result$runtime <- difftime(endTime, startTime, units = "secs")
  return(result)
}
