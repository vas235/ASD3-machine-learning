library(data.table)

my_lib <- file.path(
  "/home/vas235/R",
  paste0("x86_64-pc-linux-gnu-library"),
  paste0(R.version$major, ".", R.version$minor)
)
.libPaths(c(my_lib, .libPaths()))

library(clusterCrit)   # calinski harabasz and davies bouldin

# parse args
args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1) stop("Usage: Rscript kmeans_shap.R <grid_index> [row_norm 0/1]")
grid_idx <- as.integer(args[1])
row_norm <- if (length(args) >= 2) as.integer(args[2]) else 0L
if (is.na(grid_idx) || grid_idx < 1) stop("grid_index must be a positive integer")
if (!row_norm %in% c(0L, 1L)) stop("row_norm must be 0 or 1")

# grid k from 2 to 13 seed from 1 to 10
param_grid <- expand.grid(k = 2:13, seed = 1:10)
if (grid_idx > nrow(param_grid)) stop("grid_index exceeds grid size")
k <- param_grid$k[grid_idx]
seed <- param_grid$seed[grid_idx]

cat(sprintf("[INFO] k=%d seed=%d row_norm=%d\n", k, seed, row_norm))

# load shap matrix oof
shap_candidates <- c("xgboost_shap_oof_all__all.288.csv", file.path("..", "xgboost_shap.csv"))
shap_path <- shap_candidates[file.exists(shap_candidates)][1]
if (is.na(shap_path)) stop("Could not find SHAP file: tried ", paste(shap_candidates, collapse = ", "))

cat("[INFO] Reading SHAP from:", shap_path, "\n")
shap <- fread(shap_path)

# drop id col if present
if ("row_id" %in% names(shap)) shap[, row_id := NULL]

# keep only numeric feature columns
num_cols <- names(shap)[vapply(shap, is.numeric, logical(1))]
if (length(num_cols) == 0) stop("No numeric columns found in SHAP file.")
x_mat <- as.matrix(shap[, ..num_cols])
rm(shap); gc()

# preprocess
# drop near zero variance features
sds0 <- apply(x_mat, 2, sd, na.rm = TRUE)
keep <- which(is.finite(sds0) & sds0 > 0)
if (length(keep) < 2) stop("Too few informative SHAP features after variance filter.")
if (length(keep) < ncol(x_mat)) {
  cat(sprintf("[INFO] Dropping %d near-zero-variance features\n", ncol(x_mat) - length(keep)))
  x_mat <- x_mat[, keep, drop = FALSE]
}
gc()

# z score per column
means <- colMeans(x_mat, na.rm = TRUE)
sds <- apply(x_mat, 2, sd, na.rm = TRUE)
x_mat <- sweep(x_mat, 2, means, FUN = "-")
x_mat <- sweep(x_mat, 2, sds,   FUN = "/")
rm(means, sds, sds0); gc()

# optional row l2 normalize unit length
if (row_norm == 1L) {
  nrms <- sqrt(rowSums(x_mat^2))
  nz <- nrms > 0
  x_mat[nz, ] <- x_mat[nz, , drop = FALSE] / nrms[nz]
  cat("[INFO] Applied row L2 normalization\n")
  rm(nrms, nz); gc()
}

# drop rows with na or inf as a guard
good_rows <- which(rowSums(!is.finite(x_mat)) == 0)
if (length(good_rows) < nrow(x_mat)) {
  cat(sprintf("[WARN] Dropping %d rows with NA/Inf after preprocessing\n", nrow(x_mat) - length(good_rows)))
  x_mat <- x_mat[good_rows, , drop = FALSE]
}
gc()

# k means
set.seed(seed)
km <- kmeans(x_mat, centers = k, nstart = 5, iter.max = 100)
gc()

# metrics ch and db only
crit <- tryCatch({
  # intCriteria avoids building a full n by n distance matrix
  intCriteria(x_mat, as.integer(km$cluster), c("Calinski_Harabasz", "Davies_Bouldin"))
}, error = function(e) {
  cat("[WARN] intCriteria failed: ", conditionMessage(e), "\n", sep = "")
  list(calinski_harabasz = NA_real_, davies_bouldin = NA_real_)
})

# save one line result
res <- data.table(
  k = k,
  seed = seed,
  row_norm = row_norm,
  p_used = ncol(x_mat),
  silhouette = NA_real_,  # intentionally na to avoid memory blow ups
  calinski_harabasz = as.numeric(crit$calinski_harabasz),
  davies_bouldin = as.numeric(crit$davies_bouldin)
)

dir.create("cluster_k_and_seed_output", showWarnings = FALSE, recursive = TRUE)
outfile <- sprintf("cluster_k_and_seed_output/kmeans_shap_k%02d_seed%02d_norm%d.csv", k, seed, row_norm)
fwrite(res, outfile)
cat("[DONE] Wrote:", outfile, "\n")
