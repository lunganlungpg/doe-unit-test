# Checks of a design matrix X and a named list Z of incidence matrices.
# sigma: named expected standard deviations, one for each element of Z and "residual".
# Every expect_* function stops with a message or returns its number invisibly, so it
# works alone, in stopifnot() style scripts and inside testthat::test_that().

#' Incidence matrix of a grouping factor.
incidence <- function(g) {
  g <- factor(g, unique(g))
  outer(as.integer(g), seq_len(nlevels(g)), "==") + 0
}

null_basis <- function(X) {
  s <- svd(X, nu = 0, nv = ncol(X))
  r <- sum(s$d > 1e-8 * max(dim(X)) * s$d[1])
  s$v[, seq_len(ncol(X)) > r, drop = FALSE]
}

#' X has linearly independent columns.
expect_full_rank <- function(X) {
  N <- null_basis(X)
  if (ncol(N) > 0) {
    used <- rowSums(abs(N)) > 1e-6
    names <- if (is.null(colnames(X))) paste0("x", seq_len(ncol(X))) else colnames(X)
    stop("X has ", ncol(X), " columns but rank ", ncol(X) - ncol(N),
         "; dependent: ", paste(names[used], collapse = ", "), call. = FALSE)
  }
  invisible(ncol(X))
}

#' The contrast l'b can be estimated.
expect_estimable <- function(X, l, name = "contrast") {
  if (any(abs(crossprod(null_basis(X), l)) > 1e-7 * max(1, sqrt(sum(l^2))))) {
    stop(name, " is not estimable", call. = FALSE)
  }
  invisible(TRUE)
}

pieces <- function(X, l, Z, sigma) {
  B <- c(lapply(Z, tcrossprod), list(residual = diag(nrow(X))))
  s <- sigma[names(B)]
  if (anyNA(s)) stop("sigma needs values for: ", paste(names(B), collapse = ", "), call. = FALSE)
  V <- Reduce(`+`, Map(function(b, v) b * v^2, B, s))
  W <- solve(V)
  XWX <- crossprod(X, W %*% X)
  e <- eigen(XWX, symmetric = TRUE)
  k <- e$values > 1e-11 * e$values[1]
  C <- e$vectors[, k, drop = FALSE] %*% (t(e$vectors[, k, drop = FALSE]) / e$values[k])
  list(B = B, W = W, C = C, a = W %*% X %*% C %*% l, scale = s^2)
}

#' Variance of l'b under the planned model.
contrast_variance <- function(X, l, Z = list(), sigma = c(residual = 1)) {
  sum(l * (pieces(X, l, Z, sigma)$C %*% l))
}

#' Satterthwaite degrees of freedom; 0 if the error variance cannot be estimated.
contrast_df <- function(X, l, Z = list(), sigma = c(residual = 1)) {
  p <- pieces(X, l, Z, sigma)
  P <- p$W - p$W %*% X %*% p$C %*% crossprod(X, p$W)
  PB <- lapply(p$B, function(b) P %*% b)
  s <- ifelse(p$scale > 0, p$scale, 1)
  g <- vapply(p$B, function(b) sum(p$a * (b %*% p$a)), 0) * s
  M <- 0.5 * outer(seq_along(PB), seq_along(PB),
                   Vectorize(function(i, j) sum(PB[[i]] * t(PB[[j]])))) * outer(s, s)
  e <- eigen(M, symmetric = TRUE)
  k <- e$values > 1e-9 * e$values[1]
  h <- drop(crossprod(e$vectors, g))
  if (any(abs(h[!k]) > 1e-6 * sqrt(sum(g^2)))) return(0)
  2 * sum(l * (p$C %*% l))^2 / sum(h[k]^2 / e$values[k])
}

#' Smallest difference that a two-sided t test finds with the given power.
detectable <- function(se, df, power = 0.8, alpha = 0.05) {
  if (df <= 0) return(Inf)
  q <- qt(1 - alpha / 2, df)
  # the noncentral t of base R is limited to noncentralities below 37.6
  gap <- function(d) pt(q, df, d, lower.tail = FALSE) + pt(-q, df, d) - power
  if (gap(37) < 0) return(Inf)
  se * uniroot(gap, c(0, 37), tol = 1e-9)$root
}

#' At least `at_least` error degrees of freedom for the contrast.
expect_error_df <- function(X, l, Z = list(), sigma = c(residual = 1), at_least = 1,
                            name = "contrast") {
  df <- contrast_df(X, l, Z, sigma)
  if (df < at_least - 1e-6) {
    stop(name, " has ", signif(df, 3), " error degrees of freedom < ", at_least,
         if (df == 0) "; its error variance cannot be estimated", call. = FALSE)
  }
  invisible(df)
}

#' A true difference of this size is found with the given power.
expect_detects <- function(X, l, difference, Z = list(), sigma = c(residual = 1),
                           power = 0.8, alpha = 0.05, name = "contrast") {
  expect_estimable(X, l, name)
  m <- detectable(sqrt(contrast_variance(X, l, Z, sigma)), contrast_df(X, l, Z, sigma),
                  power, alpha)
  if (m > difference * (1 + 1e-9)) {
    stop(name, ": the smallest difference found with ", 100 * power, "% power is ",
         signif(m, 3), " > ", difference, call. = FALSE)
  }
  invisible(m)
}
