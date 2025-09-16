library(data.table)
library(mclust)  # adjusted rand index

# load per seed metrics
metrics_files <- list.files(
  "cluster_k_and_seed_output",
  pattern = "^k4_stability_seed\\d+\\.csv$",
  full.names = TRUE
)
if (length(metrics_files) == 0) stop("no k4_stability_seed*.csv files found in cluster_k_and_seed_output")

metrics_dt <- rbindlist(lapply(metrics_files, fread), use.names = TRUE, fill = TRUE)
metrics_dt <- metrics_dt[is.finite(calinski_harabasz) & is.finite(davies_bouldin)]

# load label files and compute pairwise ari
label_files <- list.files(
  "k4_labels",
  pattern = "^labels_k4_seed\\d+\\.csv$",
  full.names = TRUE
)
if (length(label_files) == 0) stop("no label files found in k4_labels")

get_seed <- function(p) as.integer(sub("^.*seed(\\d+)\\.csv$", "\\1", basename(p)))
seeds <- sort(vapply(label_files, get_seed, integer(1)))
cluster_labels <- lapply(sprintf("k4_labels/labels_k4_seed%03d.csv", seeds), fread)

# align ids
ids_reference <- cluster_labels[[1]]$id
for (i in seq_along(cluster_labels)) {
  if (!identical(cluster_labels[[i]]$id, ids_reference)) {
    setkey(cluster_labels[[i]], id)
    cluster_labels[[i]] <- cluster_labels[[i]][.(ids_reference)]
  }
}

# ari matrix
n_seeds <- length(seeds)
ari_mat <- matrix(NA_real_, n_seeds, n_seeds, dimnames = list(seeds, seeds))
for (i in seq_len(n_seeds)) {
  for (j in i:n_seeds) {
    ari_val <- adjustedRandIndex(cluster_labels[[i]]$cluster, cluster_labels[[j]]$cluster)
    ari_mat[i, j] <- ari_mat[j, i] <- ari_val
  }
}

# per seed stability stats
mean_ari   <- rowMeans(ari_mat, na.rm = TRUE)
median_ari <- apply(ari_mat, 1, function(r) median(r[is.finite(r)], na.rm = TRUE))
overall_median_pairwise_ari <- median(ari_mat[upper.tri(ari_mat)], na.rm = TRUE)

ari_summary_dt <- data.table(seed = seeds, mean_ari = mean_ari, median_ari = median_ari)

# join stability back onto metrics
metrics_dt <- merge(metrics_dt, ari_summary_dt, by = "seed", all.x = TRUE)

# quick variability snapshot keep ch db no twss
fmt <- function(x) sprintf("%.4f", x)
rng <- function(x) c(min(x, na.rm = TRUE), median(x, na.rm = TRUE), max(x, na.rm = TRUE))

ch_rng  <- rng(metrics_dt$calinski_harabasz)
db_rng  <- rng(metrics_dt$davies_bouldin)
ari_rng <- rng(metrics_dt$mean_ari)

# winsor metrics only print if present
has_winsor <- all(c("ari_winsorized", "winsor_p") %in% names(metrics_dt))
if (has_winsor) {
  winsor_rng <- rng(metrics_dt$ari_winsorized)
}

# tails only no skew median fraction greater than 3 sd if present
has_tail <- "tail3_median" %in% names(metrics_dt)
if (has_tail) {
  typical_tail3 <- median(metrics_dt$tail3_median, na.rm = TRUE)
}

# pick a seed lowest seed with median ari equal to 1 within epsilon
eps <- 1e-6
candidates <- metrics_dt[abs(median_ari - 1) < eps, seed]
recommended_seed <- if (length(candidates)) min(candidates) else metrics_dt[which.max(median_ari), seed]

# console recap plain and compact
cat("\n================  k=4 CLUSTER STABILITY (PRINT-ONLY)  ================\n")
cat(sprintf("Seeds evaluated: %d\n", n_seeds))
cat(sprintf("Overall median pairwise ARI across all seeds: %s\n", fmt(overall_median_pairwise_ari)))

cat("\nWithin-seed metrics (range across seeds):\n")
cat(sprintf("  Calinski–Harabasz:  min=%s  median=%s  max=%s\n", fmt(ch_rng[1]), fmt(ch_rng[2]), fmt(ch_rng[3])))
cat(sprintf("  Davies–Bouldin:     min=%s  median=%s  max=%s\n", fmt(db_rng[1]), fmt(db_rng[2]), fmt(db_rng[3])))
cat(sprintf("  Mean ARI (vs others): min=%s  median=%s  max=%s\n", fmt(ari_rng[1]), fmt(ari_rng[2]), fmt(ari_rng[3])))
if (has_winsor) {
  cat(sprintf("  Winsor-robust ARI:  min=%s  median=%s  max=%s\n", fmt(winsor_rng[1]), fmt(winsor_rng[2]), fmt(winsor_rng[3])))
}
if (has_tail) {
  cat(sprintf("  Tails (robust): typical fraction > 3 SD = %s\n", fmt(typical_tail3)))
}

stable <- overall_median_pairwise_ari >= 0.9999
if (stable) {
  cat("\nConclusion: Cluster labels are effectively identical across seeds (ARI ≈ 1).\n")
  cat("Recommendation: choose any seed with ARI ≈ 1 (e.g., seed 1).\n")
} else {
  cat("\nConclusion: Some variability across seeds.\n")
  cat(sprintf("Recommendation: choose the seed with highest median ARI (here: %d).\n", recommended_seed))
}

# per seed short table default
cat("\nPer-seed stability (mean, median ARI):\n")
metrics_dt_small <- metrics_dt[order(seed), .(seed, mean_ari = fmt(mean_ari), median_ari = fmt(median_ari))]
print(metrics_dt_small, row.names = FALSE)

cat("\n======================================================================\n")
