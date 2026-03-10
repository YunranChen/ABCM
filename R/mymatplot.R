#' Plot a Square Matrix as a Heatmap
#'
#' Displays a square matrix as a color image with optional group boundaries.
#'
#' @param sqmat Square numeric matrix to plot.
#' @param cuts Number of color bins (default 30).
#' @param labels Vector of labels for rows/columns.
#' @param reorder Permutation vector for reordering rows/columns.
#' @param groups Vector of group sizes for boundary lines.
#' @param resize.labels Scaling factor for axis label size.
#' @param ... Additional arguments passed to \code{image()}.
#'
#' @examples
#' Sigma <- rbcm(csizes = c(3, 4, 3))
#' mymatplot(Sigma, groups = c(3, 4, 3))
#'
#' @export
mymatplot <- function(sqmat, cuts = 30, labels = 1:nrow(sqmat),
                      reorder = 1:n, groups = rep(1, n),
                      resize.labels = 0.4, ...) {
  n <- nrow(sqmat)
  cols <- hcl.colors(cuts, "terrain")
  image(1:n, 1:n, sqmat[reorder, rev(reorder)],
        axes = FALSE, ann = FALSE, col = cols, ...)
  axis(3, at = 1:n, labels = reorder, las = 3, cex.axis = resize.labels)
  axis(2, at = 1:n, labels = rev(reorder), las = 1, cex.axis = resize.labels)
  abline(v = 0.5 + cumsum(groups), col = gray(0.5))
  abline(h = 0.5 + cumsum(rev(groups)), col = gray(0.5))
}
