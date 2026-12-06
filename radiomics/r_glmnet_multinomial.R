#!/usr/bin/env Rscript

# Fold-local grouped multinomial LASSO using the reference glmnet package.
# Input CSV columns: __target__, __foldid__, followed by numeric predictors.

suppressPackageStartupMessages(library(glmnet))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 4L) {
  stop("Usage: Rscript r_glmnet_multinomial.R input.csv output_dir seed nlambda")
}

input_path <- args[[1L]]
output_dir <- args[[2L]]
seed <- as.integer(args[[3L]])
nlambda <- as.integer(args[[4L]])
if (is.na(nlambda) || nlambda < 20L) stop("nlambda must be at least 20")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

dat <- read.csv(input_path, check.names = FALSE, stringsAsFactors = FALSE)
if (!all(c("__target__", "__foldid__") %in% names(dat))) {
  stop("Input must contain __target__ and __foldid__ columns")
}

y <- factor(dat[["__target__"]])
foldid <- as.integer(dat[["__foldid__"]])
x <- as.matrix(dat[, setdiff(names(dat), c("__target__", "__foldid__")), drop = FALSE])
storage.mode(x) <- "double"

if (nlevels(y) != 3L) {
  stop(sprintf("Expected exactly three target classes, got %d", nlevels(y)))
}
if (any(!is.finite(x))) {
  stop("Non-finite predictor values supplied to glmnet")
}

set.seed(seed)
cvfit <- cv.glmnet(
  x = x,
  y = y,
  family = "multinomial",
  alpha = 1,
  type.measure = "deviance",
  type.multinomial = "grouped",
  foldid = foldid,
  nlambda = nlambda,
  standardize = TRUE,
  grouped = TRUE,
  parallel = FALSE
)

coef_list <- coef(cvfit, s = "lambda.1se")
feature_names <- colnames(x)
coefficient_rows <- lapply(seq_along(coef_list), function(class_index) {
  mat <- as.matrix(coef_list[[class_index]])
  data.frame(
    feature = rownames(mat),
    class = levels(y)[[class_index]],
    coefficient = as.numeric(mat[, 1L]),
    stringsAsFactors = FALSE
  )
})
coefficient_table <- do.call(rbind, coefficient_rows)
write.csv(coefficient_table, file.path(output_dir, "coefficients.csv"), row.names = FALSE)

selected <- unique(coefficient_table$feature[
  coefficient_table$feature != "(Intercept)" & abs(coefficient_table$coefficient) > 1e-12
])
write.csv(data.frame(feature = selected), file.path(output_dir, "selected_features.csv"), row.names = FALSE)

# Export the complete coefficient path only for features retained at
# lambda.1se.  For grouped multinomial LASSO each feature has one coefficient
# per outcome class; retaining the class-specific values allows a grouped L2
# norm path to be plotted without refitting or inventing intermediate values.
if (length(selected) > 0L) {
  beta_list <- cvfit$glmnet.fit$beta
  path_lambda <- cvfit$glmnet.fit$lambda
  path_rows <- lapply(seq_along(beta_list), function(class_index) {
    beta_matrix <- as.matrix(beta_list[[class_index]])
    beta_matrix <- beta_matrix[selected, , drop = FALSE]
    data.frame(
      feature = rep(rownames(beta_matrix), times = ncol(beta_matrix)),
      class = levels(y)[[class_index]],
      lambda = rep(path_lambda, each = nrow(beta_matrix)),
      log_lambda = rep(log(path_lambda), each = nrow(beta_matrix)),
      coefficient = as.numeric(beta_matrix),
      selected_at_lambda_1se = TRUE,
      stringsAsFactors = FALSE
    )
  })
  coefficient_path <- do.call(rbind, path_rows)
} else {
  coefficient_path <- data.frame(
    feature = character(),
    class = character(),
    lambda = numeric(),
    log_lambda = numeric(),
    coefficient = numeric(),
    selected_at_lambda_1se = logical(),
    stringsAsFactors = FALSE
  )
}
write.csv(
  coefficient_path,
  file.path(output_dir, "coefficient_path_selected.csv"),
  row.names = FALSE
)

curve <- data.frame(
  lambda = cvfit$lambda,
  mean_deviance = cvfit$cvm,
  standard_error = cvfit$cvsd,
  n_nonzero = cvfit$nzero
)
write.csv(curve, file.path(output_dir, "cv_curve.csv"), row.names = FALSE)
write.csv(
  data.frame(
    lambda_min = cvfit$lambda.min,
    lambda_1se = cvfit$lambda.1se,
    nlambda_requested = nlambda,
    n_selected = length(selected),
    objective = "multinomial_deviance",
    penalty = "grouped_multinomial_lasso"
  ),
  file.path(output_dir, "metadata.csv"),
  row.names = FALSE
)
