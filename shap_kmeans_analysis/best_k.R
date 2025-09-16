library(data.table)

# load and combine results from shap runs
input_dir <- "cluster_k_and_seed_output"
result_files <- list.files(
  input_dir,
  pattern = "^kmeans_shap_k\\d+_seed\\d+_norm[01]\\.csv$",
  full.names = TRUE
)
if (!length(result_files)) stop("No results found in ", input_dir)

results_dt <- rbindlist(lapply(result_files, fread), use.names = TRUE, fill = TRUE)

cat(sprintf(
  "# files: %d | unique k: %s | seeds: %s | row_norm: %s\n",
  length(result_files),
  paste(sort(unique(results_dt$k)), collapse = ","),
  paste(sort(unique(results_dt$seed)), collapse = ","),
  paste(sort(unique(results_dt$row_norm)), collapse = ",")
))

# keep rows with finite ch and db for ranking
results_valid <- results_dt[is.finite(calinski_harabasz) & is.finite(davies_bouldin)]
if (!nrow(results_valid)) stop("No finite CH/DB rows available for ranking.")

# rank within seed and row_norm ch higher better db lower better
results_valid[, ch_rank := frank(-calinski_harabasz, ties.method = "min"), by = .(seed, row_norm)]
results_valid[, db_rank := frank(davies_bouldin,       ties.method = "min"), by = .(seed, row_norm)]
results_valid[, rank_sum := ch_rank + db_rank]

# save combined per run metrics including ranks
fwrite(results_valid, "kmeans_shap_cluster_metrics.csv")

# summarize by k and row_norm
summary_by_k <- results_valid[
  ,
  .(
    runs      = .N,
    mean_rank = mean(rank_sum),
    var_rank  = var(rank_sum),
    mean_ch   = mean(calinski_harabasz),
    sd_ch     = sd(calinski_harabasz),
    mean_db   = mean(davies_bouldin),
    sd_db     = sd(davies_bouldin)
  ),
  by = .(k, row_norm)
]

# small variance penalty to break ties then rank within each row_norm
summary_by_k[, overall_score := mean_rank + 0.01 * fifelse(is.finite(var_rank), var_rank, 0)]
summary_by_k[, overall_rank  := frank(overall_score, ties.method = "min"), by = row_norm]

# report best k per row_norm and save summary
best_per_norm <- summary_by_k[summary_by_k[, .I[which.min(overall_score)], by = row_norm]$V1]

for (rn in sort(unique(summary_by_k$row_norm))) {
  row <- best_per_norm[row_norm == rn]
  cat(sprintf(
    "Best k (row_norm=%d): k=%d | mean_rank=%.3f | CH=%.1f±%.1f | DB=%.3f±%.3f | runs=%d\n",
    rn, row$k, row$mean_rank, row$mean_ch, row$sd_ch, row$mean_db, row$sd_db, row$runs
  ))
}

setorder(summary_by_k, row_norm, overall_rank, k)
fwrite(summary_by_k, "kmeans_shap_rank_summary.csv")

# optional quick trends across k for each row_norm
trend_ch_dt <- summary_by_k[, .(k, row_norm, mean_ch)]
trend_db_dt <- summary_by_k[, .(k, row_norm, mean_db)]
fwrite(trend_ch_dt[order(row_norm, k)], "kmeans_shap_trend_ch.csv")
fwrite(trend_db_dt[order(row_norm, k)], "kmeans_shap_trend_db.csv")
