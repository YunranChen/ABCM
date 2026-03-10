# ABCM Tutorial: Block Covariance Model Estimation

This tutorial walks through the complete ABCM workflow — from generating
synthetic data to running Bayesian covariance estimation and interpreting
the results.

## 1. Installation

```r
# From a local clone
install.packages("ABCM", repos = NULL, type = "source")

# Or via devtools
devtools::install("path/to/ABCM")
```

Make sure the dependencies **Rcpp**, **RcppArmadillo**, and **Matrix** are
installed.  For the tutorial below, **MASS** is used to draw multivariate
normal samples.

```r
library(ABCM)
library(MASS)      # for mvrnorm()
```

---

## 2. Generate Synthetic Data with `rbcm()`

`rbcm()` draws a random covariance matrix from the BCM prior.  You specify
the **cluster sizes** — these determine which variables share the same
within-block covariance structure.

```r
set.seed(42)

# Three clusters of sizes 4, 3, 3  →  n = 10 variables
csizes <- c(4, 3, 3)
n <- sum(csizes)               # 10

# Draw a true covariance matrix from the BCM prior
Sigma_true <- rbcm(csizes = csizes)
```

`Sigma_true` is a 10 × 10 symmetric positive-definite matrix with a block
structure: variables within the same cluster have stronger covariance.

### Visualize the true covariance

```r
mymatplot(Sigma_true, groups = csizes)
```

### Generate observed data

Draw `J` replicates (columns) from a multivariate normal with mean zero:

```r
J <- 50                        # number of replicates
data <- t(mvrnorm(J, mu = rep(0, n), Sigma = Sigma_true))
# data is n × J  (rows = variables, columns = replicates)
```

> **Convention**: ABCM expects the data matrix with **rows = variables** and
> **columns = replicates (samples)**.

---

## 3. Run MCMC with `bcm()`

### 3.1 Basic call

```r
set.seed(123)
result <- bcm(data, nsamp = 500, thin = 10, verbose = TRUE)
```

| Argument | Meaning | Default |
|----------|---------|---------|
| `nsamp`  | Number of posterior draws to keep | 1000 |
| `thin`   | Gap between saved draws (total iterations = `nsamp × thin`) | 10 |
| `verbose`| Print progress (TRUE / FALSE / integer frequency) | FALSE |

### 3.2 Choosing the hyperparameter method

The `method` argument controls how the hyperparameters
(df_extra, a, b, c, lam_shape) are handled:

| Method | Description | When to use |
|--------|-------------|-------------|
| `"ck"` | Fixed at weakly informative defaults | Quick exploratory runs |
| `"opt"` | BFGS-optimized every iteration | Good default for moderate data |
| `"mcmc"` | Metropolis-Hastings adaptive updates | Full Bayesian inference |

```r
result_opt  <- bcm(data, nsamp = 500, thin = 10, method = "opt")
result_mcmc <- bcm(data, nsamp = 500, thin = 10, method = "mcmc")
```

### 3.3 MFM vs DPM prior

By default, `bcm()` uses the **MFM** (Mixture of Finite Mixtures) prior on
cluster assignments.  To use a **DPM** (Dirichlet Process Mixture) prior
instead:

```r
result_dpm <- bcm(data, nsamp = 500, thin = 10, MFM = FALSE)
```

### 3.4 Full argument reference

```r
bcm(data,
    nsamp = 1000,       # posterior draws to keep
    thin = 10,          # thinning interval
    clust.labels = NULL, # initial cluster labels (NULL = random)
    hyper = list(GAMMA = 1, LAMBDA = 1, KMAX = Inf),
    method = "ck",       # "ck", "opt", or "mcmc"
    df_extra = 2,        # extra df for inverse-Wishart prior
    a = 0.5, b = 0, c = 0,  # A0 prior parameters
    lam_shape = 2,       # lambda prior shape
    nRep = 5,            # SAMS proposals and Gibbs scans per thin step
    nu = 1.5,            # Beta(nu,nu) pair-selection parameter
    temp = 1,            # SAMS tempering (1 = standard)
    MFM = TRUE,          # TRUE = MFM prior, FALSE = DPM prior
    verbose = FALSE)
```

---

## 4. Inspect the Results

`bcm()` returns a list.  Here is what each component contains:

| Component | Dimensions | Description |
|-----------|-----------|-------------|
| `logpost` | length `nsamp` | Log-posterior at each saved iteration |
| `cluster.labels` | n × nsamp | Cluster assignments per iteration |
| `Sigma` | n × n × nsamp | Sampled covariance matrices |
| `Sigma.rb` | n × n × nsamp | Rao-Blackwellized covariance estimates |
| `par.hy` | 5 × nsamp | Hyperparameter draws (df_extra, a, b, c, lam_shape) |
| `SAMS` | scalar | SAMS split/merge acceptance rate |
| `hy.acpt` | scalar | Hyperparameter MH acceptance rate |
| `co.clust` | n × n | Posterior co-clustering probability matrix |
| `runtime` | difftime | Elapsed wall-clock time |

### 4.1 Trace plot of log-posterior

```r
plot(result$logpost, type = "l", xlab = "Iteration", ylab = "Log-posterior")
```

A healthy chain shows rapid mixing after an initial burn-in phase.

### 4.2 Posterior mean covariance

```r
Sigma_hat <- apply(result$Sigma, 1:2, mean)
mymatplot(Sigma_hat, groups = csizes)
```

The Rao-Blackwellized estimate is often more accurate:

```r
Sigma_rb <- apply(result$Sigma.rb, 1:2, mean)
mymatplot(Sigma_rb, groups = csizes)
```

### 4.3 Co-clustering probabilities

`co.clust[i, j]` is the posterior probability that variables `i` and `j`
belong to the same cluster:

```r
mymatplot(result$co.clust, groups = csizes)
```

Values close to 1 on the diagonal blocks indicate the model recovered the
true cluster structure.

### 4.4 Posterior cluster labels

```r
# Most common label assignment (mode across samples)
tab <- apply(result$cluster.labels, 1, function(x) {
  as.integer(names(which.max(table(x))))
})
print(tab)
```

### 4.5 Number of clusters over time

```r
n_clust <- apply(result$cluster.labels, 2, function(x) length(unique(x)))
plot(n_clust, type = "l", xlab = "Iteration", ylab = "# Clusters")
```

---

## 5. Oracle Estimator with `bcm.oracle()`

If you know the true cluster labels, `bcm.oracle()` gives a point estimate
without running MCMC.  This is useful for comparing methods.

```r
true_labels <- rep(1:3, csizes)

Sigma_mle   <- bcm.oracle(data, clust.labels = true_labels, method = "mle")
Sigma_ck    <- bcm.oracle(data, clust.labels = true_labels, method = "ck")
Sigma_learn <- bcm.oracle(data, clust.labels = true_labels, method = "learn")
```

| Method | Description |
|--------|-------------|
| `"mle"` | Maximum likelihood (plug-in) estimate |
| `"ck"` | Bayes estimate with weakly informative prior |
| `"learn"` | Empirical Bayes — optimizes hyperparameters then computes posterior mean |

---

## 6. Visualization with `mymatplot()`

`mymatplot()` renders any square matrix as a heatmap with optional group
boundary lines.

```r
par(mfrow = c(1, 3))
mymatplot(Sigma_true, groups = csizes)   # truth
title("True Σ")
mymatplot(Sigma_hat, groups = csizes)    # estimated
title("Posterior Mean Σ")
mymatplot(result$co.clust, groups = csizes)
title("Co-clustering Prob")
```

**Arguments:**

| Argument | Description |
|----------|-------------|
| `sqmat` | Square matrix to plot |
| `cuts` | Number of color bins (default 30) |
| `labels` | Axis labels |
| `reorder` | Permutation for row/column reordering |
| `groups` | Cluster sizes — draws boundary lines at block edges |
| `resize.labels` | Label font scaling (default 0.4) |

---

## 7. Putting It All Together

A complete reproducible analysis:

```r
library(ABCM)
library(MASS)

# ---- Generate data ----
set.seed(42)
csizes <- c(5, 5, 5)
Sigma_true <- rbcm(csizes = csizes)
data <- t(mvrnorm(100, rep(0, 15), Sigma_true))

# ---- Run MCMC ----
set.seed(1)
fit <- bcm(data, nsamp = 1000, thin = 10, method = "opt", verbose = TRUE)

# ---- Diagnostics ----
cat("Runtime:", format(fit$runtime), "\n")
cat("SAMS acceptance:", round(fit$SAMS, 3), "\n")
cat("Hyper MH acceptance:", round(fit$hy.acpt, 3), "\n")

# ---- Posterior summaries ----
Sigma_hat <- apply(fit$Sigma.rb, 1:2, mean)  # Rao-Blackwellized

# ---- Visual comparison ----
par(mfrow = c(1, 3))
mymatplot(Sigma_true, groups = csizes); title("True")
mymatplot(Sigma_hat, groups = csizes);  title("Estimated")
mymatplot(fit$co.clust, groups = csizes); title("Co-clustering")

# ---- Estimation error ----
cat("Frobenius error:", norm(Sigma_hat - Sigma_true, "F"), "\n")
```

---

## 8. Performance Notes

The ABCM package implements the entire MCMC loop in C++ (via RcppArmadillo),
achieving **10–20× speedup** over the pure R implementation.  The bottleneck
functions — marginal likelihood computation, SAMS proposals, cluster summary
updates, and covariance sampling — all run in compiled C++ code.

All random number generation uses R's RNG, so results are reproducible with
`set.seed()`.

| Data size (n) | J=30, nsamp=50 | Speedup vs pure R |
|:---:|:---:|:---:|
| 10 | 0.04 s | ~20× |
| 20 | 0.15 s | ~10× |
| 30 | 0.20 s | ~10× |
