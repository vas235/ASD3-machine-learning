library(data.table)
library(mclust)        # adjusted rand index
library(e1071)         # skewness

my_lib <- file.path(
  "/home/vas235/R",
  paste0("x86_64-pc-linux-gnu-library"),
  paste0(R.version$major, ".", R.version$minor)
)
.libPaths(c(my_lib, .libPaths()))
library(clusterCrit)   # calinski harabasz and davies bouldin

# args k row_norm 0 or 1 nstart seed optional winsor_p default 0.01
args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 4L) {
  stop("Usage: Rscript k4_stability.R <k> <row_norm:0/1> <nstart> <seed> [winsor_p=0.01]")
}
k         <- as.integer(args[1])
row_norm  <- as.integer(args[2])
nstart    <- as.integer(args[3])
seed_idx  <- as.integer(args[4])
winsor_p  <- if (length(args) >= 5) as.numeric(args[5]) else 0.01

cat(sprintf("[INFO] k=%d row_norm=%d nstart=%d seed=%d winsor_p=%.3f\n",
            k, row_norm, nstart, seed_idx, winsor_p))

in_csv <- file.path("..", "xgboost_shap.csv")
dir.create("results_shap", showWarnings = FALSE, recursive = TRUE)
lab_dir <- sprintf("k%d_labels", k)
dir.create(lab_dir, showWarnings = FALSE, recursive = TRUE)

# helpers
# fit and apply z score once reuse the same mu sd and kept cols for winsor path
zscore_fit <- function(M) {
  sds  <- apply(M, 2, sd, na.rm = TRUE)
  keep <- which(is.finite(sds) & sds > 0)
  M2   <- M[, keep, drop = FALSE]
  mu   <- colMeans(M2, na.rm = TRUE)
  sdv  <- sds[keep]
  Xz   <- sweep(sweep(M2, 2, mu, "-"), 2, sdv, "/")
  list(Xz = Xz, mu = mu, sd = sdv, keep = keep)
}
zscore_apply <- function(M, fit) {
  Xk <- M[, fit$keep, drop = FALSE]
  sweep(sweep(Xk, 2, fit$mu, "-"), 2, fit$sd, "/")
}
l2_rows <- function(M) {
  nr <- sqrt(rowSums(M^2)); nr[nr == 0] <- 1
  sweep(M, 1, nr, "/")
}
winsorize_col <- function(v, p = 0.01) {
  q <- quantile(v, c(p, 1 - p), na.rm = TRUE, names = FALSE, type = 7)
  pmin(pmax(v, q[1]), q[2])
}

# load and preprocess
shap <- fread(in_csv)

# match old pipeline drop non feature columns row_id and period
drop_cols <- intersect(c("row_id", "period"), names(shap))
if (length(drop_cols)) shap[, (drop_cols) := NULL]

# keep only numeric shap features after the drop
num_cols <- names(shap)[vapply(shap, is.numeric, logical(1))]
Xraw <- as.matrix(shap[, ..num_cols])

rm(shap); gc()

# fit z score once on raw optionally l2 normalize rows
fit <- zscore_fit(Xraw)
Xz  <- fit$Xz
X   <- if (row_norm == 1L) l2_rows(Xz) else Xz

# kmeans on original
set.seed(seed_idx)
km <- kmeans(X, centers = k, nstart = nstart, iter.max = 100)

# internal indices on the space used by k means
crit <- intCriteria(X, as.integer(km$cluster), c("Calinski_Harabasz", "Davies_Bouldin"))
ch   <- as.numeric(crit$calinski_harabasz)
db   <- as.numeric(crit$davies_bouldin)
twss <- sum(km$withinss)

# skew and tail summaries after z score before optional l2
skew_vec  <- apply(Xz, 2, function(v) e1071::skewness(v, na.rm = TRUE, type = 2))
tail3_vec <- apply(Xz, 2, function(v) mean(abs(v) > 3, na.rm = TRUE))
skew_med  <- stats::median(skew_vec,  na.rm = TRUE); skew_max  <- max(skew_vec,  na.rm = TRUE)
tail3_med <- stats::median(tail3_vec, na.rm = TRUE); tail3_max <- max(tail3_vec, na.rm = TRUE)

# winsor robustness keep scale consistent short refit
ari_wins <- NA_real_
if (is.finite(winsor_p) && winsor_p > 0 && winsor_p < 0.5) {
  # winsorize features in raw space then standardize with the same mu sd and keep
  Xw       <- apply(Xraw, 2, winsorize_col, p = winsor_p)
  Xzw      <- zscore_apply(Xw, fit)
  Xw_final <- if (row_norm == 1L) l2_rows(Xzw) else Xzw

  # refit k means on winsorized data starting from original centers
  set.seed(seed_idx)
  km_w <- kmeans(Xw_final, centers = km$centers, nstart = 1, iter.max = 20)

  ari_wins <- mclust::adjustedRandIndex(km$cluster, km_w$cluster)

  # save winsorized labels unaligned
  fwrite(
    data.table(id = seq_len(nrow(X)), cluster = km_w$cluster),
    file.path(lab_dir, sprintf("labels_k%d_seed%03d_winsor.csv", k, seed_idx))
  )
}

# save metrics and labels
fwrite(
  data.table(
    k = k, seed = seed_idx, row_norm = row_norm, nstart = nstart,
    n_obs = nrow(X), p_used = ncol(X),
    calinski_harabasz = ch, davies_bouldin = db, tot_withinss = twss,
    ari_winsorized = ari_wins, winsor_p = winsor_p,
    skew_median = skew_med, skew_max = skew_max,
    tail3_median = tail3_med, tail3_max = tail3_max
  ),
  file.path("cluster_k_and_seed_output", sprintf("k%d_stability_seed%03d.csv", k, seed_idx))
)

fwrite(
  data.table(id = seq_len(nrow(X)), cluster = km$cluster),
  file.path(lab_dir, sprintf("labels_k%d_seed%03d.csv", k, seed_idx))
)

cat("[DONE] ", sprintf("k%d_stability for seed %d\n", k, seed_idx), sep = "")
