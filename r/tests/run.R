# Plain checks: Rscript r/tests/run.R (needs the installed package)
library(doeunit)
near <- function(a, b, tol = 1e-6) stopifnot(abs(a - b) <= tol * max(1, abs(b)))
fails <- function(expr, pattern) {
  m <- tryCatch({ expr; "" }, error = conditionMessage)
  if (!grepl(pattern, m)) stop("expected an error with '", pattern, "', got '", m, "'")
}

# split plot: 4 blocks, 3 rates on whole plots, 4 varieties
t <- expand.grid(variety = factor(1:4), nitrogen = factor(1:3), block = factor(1:4))
X <- model.matrix(~ nitrogen + variety, t)
Z <- list(block = incidence(t$block), whole = incidence(interaction(t$block, t$nitrogen)))
sigma <- c(block = 0.5, whole = 0.4, residual = 0.6)
nitrogen <- c(0, 1, 0, 0, 0, 0)
variety <- c(0, 0, 0, 1, 0, 0)
near(contrast_df(X, nitrogen, Z, sigma), 6)
near(contrast_df(X, variety, Z, sigma), 33)
near(contrast_variance(X, nitrogen, Z, sigma), 2 * (0.4^2 + 0.6^2 / 4) / 4)
near(contrast_variance(X, variety, Z, sigma), 2 * 0.6^2 / 12)
# the same number as Python: doeunit.detectable(0.3535534, 6)
near(expect_detects(X, nitrogen, 1.25, Z, sigma), 1.1903771, 1e-5)
fails(expect_detects(X, nitrogen, 1, Z, sigma), "80% power")
fails(expect_error_df(X, nitrogen, Z, sigma, 7), "6 error degrees of freedom < 7")

# pseudoreplication: one chamber for each temperature
temp <- rep(0:1, each = 20)
X <- cbind(1, temp)
fails(expect_error_df(X, c(0, 1), list(chamber = incidence(temp)),
                      c(chamber = 1, residual = 1)), "cannot be estimated")

# aliasing: D = ABC gives AB = CD
F <- as.matrix(expand.grid(A = c(-1, 1), B = c(-1, 1), C = c(-1, 1)))
D <- F[, 1] * F[, 2] * F[, 3]
X <- cbind(mean = 1, F, D = D, AB = F[, 1] * F[, 2], CD = F[, 3] * D)
fails(expect_full_rank(X), "AB, CD")
fails(expect_estimable(X, c(0, 0, 0, 0, 0, 1, 0), "AB"), "AB is not estimable")
invisible(expect_estimable(X, c(0, 1, 0, 0, 0, 0, 0)))

# power of the t test agrees with power.t.test
near(detectable(sqrt(2 / 12), 22), stats::power.t.test(12, power = 0.8, strict = TRUE)$delta, 1e-4)
cat("all R checks passed\n")
