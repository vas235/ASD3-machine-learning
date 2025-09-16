options(width = 480)  # wide console tables

library(data.table)
library(ggplot2)
library(mlr3)
library(mlr3resampling)

# add local library path
my_lib <- file.path(
  "/home/vas235/R",
  paste0("x86_64-pc-linux-gnu-library"),
  paste0(R.version$major, ".", R.version$minor)
)
.libPaths(c(my_lib, .libPaths()))

# settings
k        <- 4L                  # choose the cluster count
seed     <- 4L                  # choose the seed to report
top_n    <- 10L                 # top n features to display
save_csv <- FALSE               # single switch for csv exports

# printing controls
max_feat_chars <- 120L
truncate_for_print <- function(x, max_chars = max_feat_chars) {
  y <- as.character(x)
  over <- nchar(y) > max_chars
  if (any(over)) y[over] <- paste0(substr(y[over], 1L, max_chars - 1L), "…")
  y
}

# paths
shap_path  <- file.path("..", "xgboost_shap.csv")
raw_path   <- file.path("..", "2016_2023_SOAK.csv")
cat_path   <- file.path("..", "2016_2023_SOAK_categories.csv")
rdata_path <- file.path("..", "2016_2023_ml_registry.RData")
map_dir    <- file.path("..", "variable_name_conversion_maps")
task_name  <- "all__all.288"

lab_dir <- sprintf("k%d_labels", k)
out_dir <- "k4_cluster_analysis_results"
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

# feature pretty name map
map_files <- file.path(map_dir, sprintf("nsch_%d_topical.do.var.csv", 2023:2016))
map_dt <- rbindlist(
  lapply(map_files, function(f) fread(f, select = c("variable", "desc"))),
  use.names = TRUE, fill = TRUE
)
map_dt <- map_dt[!duplicated(variable)]
vars_scan <- map_dt$variable[order(nchar(map_dt$variable), decreasing = TRUE)]
desc_scan <- map_dt$desc[order(nchar(map_dt$variable),   decreasing = TRUE)]

rename_feature <- function(x) {
  for (i in seq_along(vars_scan)) {
    v <- vars_scan[i]
    pos <- regexpr(v, x, fixed = TRUE)[1L]
    if (pos != -1L) {
      pre  <- if (pos > 1L) substr(x, 1L, pos - 1L) else ""
      post <- substr(x, pos + nchar(v), nchar(x))
      if (nchar(post) > 0L) {
        post <- sub("_", "=", post, fixed = TRUE)
        post <- gsub("_", " ", post, fixed = TRUE)
      }
      return(paste0(pre, desc_scan[i], post))
    }
  }
  gsub("_", " ", x, fixed = TRUE)
}

add_pretty <- function(dt, col = "feature") {
  dt[, feature_pretty := vapply(get(col), rename_feature, FUN.VALUE = character(1))]
  dt
}

# load shap and feature columns
shap_raw <- fread(shap_path)
stopifnot("row_id" %in% names(shap_raw))
feat_cols <- names(shap_raw)[vapply(shap_raw, is.numeric, logical(1))]
feat_cols <- setdiff(feat_cols, c("row_id", "period"))
if (length(feat_cols) < 2) stop("no usable shap features after exclusions")

# raw data and truth
raw_dt <- fread(raw_path, stringsAsFactors = TRUE)
setnames(
  raw_dt,
  gsub("['.]", "", gsub("[$]", "USD", gsub("[\\[\\],:;+?()/<> =-]", "_", names(raw_dt), perl = TRUE)))
)
stopifnot(max(shap_raw$row_id) <= nrow(raw_dt))
raw_sub <- raw_dt[shap_raw$row_id]

# truth k2q35a yes coerce to 0 1 robustly
truth_col <- "k2q35a_Yes"
stopifnot(truth_col %in% names(raw_sub))
y_raw <- raw_sub[[truth_col]]
if (is.factor(y_raw)) {
  y_pos <- as.integer(y_raw == "Yes")
} else if (is.character(y_raw)) {
  y_pos <- as.integer(tolower(y_raw) %in% c("yes", "1", "true"))
} else {
  y_pos <- as.integer(as.numeric(y_raw) == 1)
}

# category map
catmap <- fread(cat_path)
catmap[, column_name := gsub("['.]", "", gsub("[$]", "USD",
  gsub("[\\[\\],:;+?()/<> =-]", "_", column_name, perl = TRUE)))]
catmap <- unique(catmap[, .(variable = column_name, category)])

# oof predictions from bmr
load(rdata_path)  # loads bmr

score_dt  <- as.data.table(mlr3resampling::score(bmr, mlr3::msrs("classif.acc")))
score_xgb <- score_dt[task_id == task_name & algorithm == "xgboost"]

get_row_ids <- function(pred) {
  rid <- tryCatch(pred$row_ids, error = function(e) NULL)
  if (is.null(rid)) {
    d <- tryCatch(pred$data, error = function(e) NULL)
    if (!is.null(d) && "row_ids" %in% names(d)) rid <- d$row_ids
  }
  as.integer(rid)
}
get_pos_probs <- function(pred) {
  d <- pred$data
  if ("prob" %in% names(d)) {
    pr <- d$prob
    if (is.matrix(pr) || is.data.frame(pr)) {
      cn <- colnames(pr)
      j <- if (!is.null(cn)) {
        jj <- which(tolower(cn) %in% c("yes", "1"))
        if (length(jj)) jj[1] else ncol(pr)
      } else ncol(pr)
      return(as.numeric(pr[, j]))
    }
  }
  pcols <- grep("^prob[\\._]", names(d), value = TRUE)
  if (length(pcols)) {
    yescol <- grep("Yes$", pcols, ignore.case = TRUE, value = TRUE)
    use <- if (length(yescol)) yescol[1] else pcols[1]
    return(as.numeric(d[[use]]))
  }
  stop("no probability columns in prediction$data")
}

pred_parts <- vector("list", nrow(score_xgb))
for (i in seq_len(nrow(score_xgb))) {
  pred <- score_xgb$prediction[[i]]
  rid  <- get_row_ids(pred)
  pp   <- get_pos_probs(pred)
  pred_parts[[i]] <- data.table(row_id = rid, pred = pp)
}
oof_pred <- rbindlist(pred_parts, use.names = TRUE)
oof_pred <- oof_pred[row_id %in% shap_raw$row_id]
pred_agg <- oof_pred[, .(pred = mean(pred, na.rm = TRUE)), by = row_id][order(row_id)]

# age at asd diagnosis positives only
age_file <- "asd_diagnosis_age.csv"  # produced earlier aligned with shap_raw$row_id
age_dt <- fread(age_file)
if (!("row_id" %in% names(age_dt))) {
  stopifnot(ncol(age_dt) == 1L)
  age_dt[, row_id := shap_raw$row_id]
  setcolorder(age_dt, c("row_id", setdiff(names(age_dt), "row_id")))
}
age_col <- setdiff(names(age_dt), "row_id")[1L]
setnames(age_dt, age_col, "age_dx_years")
suppressWarnings(age_dt[, age_dx_years := as.numeric(age_dx_years)])

# helper read ch db for seed
read_ch_db_for_seed <- function(k, seed) {
  metrics_path <- file.path("cluster_k_and_seed_output", sprintf("k%d_stability_seed%03d.csv", k, seed))
  if (!file.exists(metrics_path)) return(list(ch = NA_real_, db = NA_real_))
  mdt <- tryCatch(fread(metrics_path), error = function(e) NULL)
  if (is.null(mdt)) return(list(ch = NA_real_, db = NA_real_))
  ch <- suppressWarnings(as.numeric(mdt$calinski_harabasz[1]))
  db <- suppressWarnings(as.numeric(mdt$davies_bouldin[1]))
  list(ch = ch, db = db)
}

# prepare binaryish features once
is_binaryish <- function(x) { u <- unique(x); u <- u[is.finite(u)]; length(u) <= 4 }
bin_feats <- intersect(feat_cols, names(raw_sub))
bin_feats <- setdiff(bin_feats, "period")
bin_feats <- bin_feats[vapply(raw_sub[, ..bin_feats], is_binaryish, logical(1))]

coerce_col_to01 <- function(v) {
  vv <- suppressWarnings(as.numeric(v))
  ifelse(is.na(vv), NA_integer_, as.integer(vv > 0))
}
if (length(bin_feats)) {
  bin_mat <- as.matrix(as.data.table(lapply(raw_sub[, ..bin_feats], coerce_col_to01)))
  colnames(bin_mat) <- bin_feats
} else {
  bin_mat <- NULL
}

# main analysis function run twice normal and winsor
run_analysis <- function(labels_dt, label_tag = "", ch_val = NA_real_, db_val = NA_real_) {
  # join predictions to labels
  pred_lab <- merge(labels_dt, pred_agg, by = "row_id", all.x = TRUE)

  # sizes
  sizes_dt <- pred_lab[, .(n = .N), by = cluster][order(cluster)]
  if (save_csv) fwrite(sizes_dt, file.path(out_dir, sprintf("cluster_sizes%s.csv", label_tag)))

  # predictions summary
  pred_sum <- pred_lab[
    ,
    .(
      n      = .N,
      mean   = mean(pred, na.rm = TRUE),
      median = median(pred, na.rm = TRUE),
      q25    = quantile(pred, 0.25, na.rm = TRUE),
      q75    = quantile(pred, 0.75, na.rm = TRUE)
    ),
    by = cluster
  ][order(cluster)]
  if (save_csv) fwrite(pred_sum, file.path(out_dir, sprintf("predictions_by_cluster%s.csv", label_tag)))

  # truth prevalence by cluster
  truth_dt <- merge(labels_dt, data.table(row_id = shap_raw$row_id, y = y_pos), by = "row_id", all.x = TRUE)
  true_rate <- truth_dt[
    ,
    .(n = .N, n_pos = sum(y, na.rm = TRUE), pos_rate = mean(y, na.rm = TRUE)),
    by = cluster
  ][order(cluster)]
  if (save_csv) fwrite(true_rate, file.path(out_dir, sprintf("true_rate_by_cluster%s.csv", label_tag)))

  # age at diagnosis positives only
  base <- merge(labels_dt[, .(row_id, cluster)],
                data.table(row_id = shap_raw$row_id, asd_ever = y_pos),
                by = "row_id", all.x = TRUE)
  base <- merge(base, age_dt, by = "row_id", all.x = TRUE)
  pos <- base[asd_ever == 1L]

  age_dx_tab <- pos[
    ,
    .(
      n_pos           = .N,
      n_pos_with_age  = sum(!is.na(age_dx_years)),
      pct_missing_age = 1 - sum(!is.na(age_dx_years)) / .N,
      median_age      = suppressWarnings(as.numeric(median(age_dx_years, na.rm = TRUE))),
      q25_age         = suppressWarnings(as.numeric(quantile(age_dx_years, 0.25, na.rm = TRUE))),
      q75_age         = suppressWarnings(as.numeric(quantile(age_dx_years, 0.75, na.rm = TRUE))),
      pct_le_3        = mean(age_dx_years <= 3, na.rm = TRUE),
      pct_le_5        = mean(age_dx_years <= 5, na.rm = TRUE),
      pct_le_8        = mean(age_dx_years <= 8, na.rm = TRUE),
      pct_gt_8        = mean(age_dx_years >  8, na.rm = TRUE)
    ),
    by = cluster
  ][order(cluster)]

  overall_age <- pos[
    ,
    .(
      cluster         = "ALL",
      n_pos           = .N,
      n_pos_with_age  = sum(!is.na(age_dx_years)),
      pct_missing_age = 1 - sum(!is.na(age_dx_years)) / .N,
      median_age      = suppressWarnings(as.numeric(median(age_dx_years, na.rm = TRUE))),
      q25_age         = suppressWarnings(as.numeric(quantile(age_dx_years, 0.25, na.rm = TRUE))),
      q75_age         = suppressWarnings(as.numeric(quantile(age_dx_years, 0.75, na.rm = TRUE))),
      pct_le_3        = mean(age_dx_years <= 3, na.rm = TRUE),
      pct_le_5        = mean(age_dx_years <= 5, na.rm = TRUE),
      pct_le_8        = mean(age_dx_years <= 8, na.rm = TRUE),
      pct_gt_8        = mean(age_dx_years >  8, na.rm = TRUE)
    )
  ]

  age_dx_tab_print <- rbindlist(list(age_dx_tab[, cluster := as.character(cluster)], overall_age), use.names = TRUE, fill = TRUE)
  setorder(age_dx_tab_print, cluster)
  if (save_csv) fwrite(age_dx_tab_print, file.path(out_dir, sprintf("age_at_dx_by_cluster%s.csv", label_tag)))

  # top signed mean shap per cluster
  signed_means <- function(v) tapply(shap_raw[[v]], labels_dt$cluster, function(z) mean(z, na.rm = TRUE))
  all_signed <- rbindlist(lapply(feat_cols, function(v) {
    m <- signed_means(v)
    data.table(feature = v, cluster = as.integer(names(m)), mean_shap = as.numeric(m))
  }), use.names = TRUE)
  top_by_cluster <- all_signed[
    ,
    .SD[order(-abs(mean_shap))][1:min(.N, top_n)],
    by = cluster
  ]
  top_by_cluster <- merge(top_by_cluster, catmap, by.x = "feature", by.y = "variable", all.x = TRUE)
  top_by_cluster <- add_pretty(top_by_cluster)
  if (save_csv) fwrite(
    top_by_cluster[order(cluster, -abs(mean_shap))],
    file.path(out_dir, sprintf("top%d_signed_shap_per_cluster%s.csv", top_n, label_tag))
  )

  # enrichment and depletion for binaryish features
  overall_prev <- sapply(bin_feats, function(nm) mean(as.numeric(raw_sub[[nm]]) > 0, na.rm = TRUE))

  enrich_list  <- vector("list", k)
  deplete_list <- vector("list", k)

  add_fisher_to_top <- function(tab, labels_dt_local) {
    if (is.null(bin_mat) || nrow(tab) == 0L) {
      tab[, `:=`(p_fisher = NA_real_)]
      return(tab)
    }
    res <- tab[
      ,
      {
        j <- match(feature, colnames(bin_mat))
        if (is.na(j)) {
          list(p_fisher = NA_real_)
        } else {
          in_mask <- (labels_dt_local$cluster == cluster)
          x <- bin_mat[, j]
          a <- sum(x[in_mask]  == 1L, na.rm = TRUE)
          b <- sum(x[in_mask]  == 0L, na.rm = TRUE)
          c <- sum(x[!in_mask] == 1L, na.rm = TRUE)
          d <- sum(x[!in_mask] == 0L, na.rm = TRUE)
          p <- tryCatch(fisher.test(matrix(c(a, b, c, d), nrow = 2))$p.value,
                        error = function(e) NA_real_)
          list(p_fisher = p)
        }
      },
      by = .(cluster, feature)
    ]
    merge(tab, res, by = c("cluster", "feature"), all.x = TRUE, sort = FALSE)
  }

  for (c in seq_len(k)) {
    idx <- which(labels_dt$cluster == c)
    prev_c <- sapply(bin_feats, function(nm) mean(as.numeric(raw_sub[[nm]][idx]) > 0, na.rm = TRUE))
    lift <- prev_c / overall_prev
    tab <- data.table(
      cluster = c,
      feature = bin_feats,
      prev_cluster = prev_c,
      prev_overall = overall_prev[bin_feats],
      lift = lift
    )
    tab <- tab[is.finite(lift) & prev_overall > 0 & prev_overall < 1]
    tab <- merge(tab, all_signed[cluster == c, .(feature, mean_shap)], by = "feature", all.x = TRUE)
    tab <- merge(tab, catmap, by.x = "feature", by.y = "variable", all.x = TRUE)
    tab <- add_pretty(tab)

    enrich_list[[c]]  <- tab[order(-lift)][1:min(.N, top_n)]
    deplete_list[[c]] <- tab[order(lift)][1:min(.N, top_n)]
  }

  enriched <- rbindlist(enrich_list,  use.names = TRUE)
  depleted <- rbindlist(deplete_list, use.names = TRUE)

  enriched <- add_fisher_to_top(enriched, labels_dt)
  depleted <- add_fisher_to_top(depleted, labels_dt)

  if (save_csv) {
    fwrite(enriched, file.path(out_dir, sprintf("top%d_enriched_binary_per_cluster%s.csv", top_n, label_tag)))
    fwrite(depleted, file.path(out_dir, sprintf("top%d_depleted_binary_per_cluster%s.csv", top_n, label_tag)))
  }

  # continuous feature summaries more than four distinct values
  cont_feats <- intersect(feat_cols, names(raw_sub))
  cont_feats <- setdiff(cont_feats, "period")
  cont_feats <- cont_feats[vapply(raw_sub[, ..cont_feats], function(x) {
    u <- unique(x); u <- u[is.finite(u)]; length(u) > 4
  }, logical(1))]

  cont_long <- rbindlist(lapply(cont_feats, function(nm) {
    byc <- tapply(raw_sub[[nm]], labels_dt$cluster, function(z) {
      c(
        mean   = mean(z, na.rm = TRUE),
        median = median(z, na.rm = TRUE),
        q25    = as.numeric(quantile(z, 0.25, na.rm = TRUE)),
        q75    = as.numeric(quantile(z, 0.75, na.rm = TRUE))
      )
    })
    data.table(
      feature = nm,
      cluster = as.integer(names(byc)),
      mean    = sapply(byc, function(v) v["mean"]),
      median  = sapply(byc, function(v) v["median"]),
      q25     = sapply(byc, function(v) v["q25"]),
      q75     = sapply(byc, function(v) v["q75"])
    )
  }), use.names = TRUE)

  cont_long <- merge(cont_long, catmap, by.x = "feature", by.y = "variable", all.x = TRUE)
  cont_long <- add_pretty(cont_long)
  if (save_csv) fwrite(
    cont_long[order(feature, cluster)],
    file.path(out_dir, sprintf("continuous_feature_summary_by_cluster%s.csv", label_tag))
  )

  # plots
  g_pred <- ggplot(pred_lab, aes(x = factor(cluster), y = pred)) +
    geom_boxplot(outlier.size = 0.6) +
    theme_bw() +
    labs(
      title = sprintf("oof prediction by cluster %s", if (nzchar(label_tag)) substr(label_tag, 2, nchar(label_tag)) else ""),
      x = "cluster",
      y = "predicted probability asd yes"
    )
  ggsave(
    file.path(out_dir, sprintf("k%d_predictions_by_cluster_boxplot_seed%03d%s.png", k, seed, label_tag)),
    g_pred, width = 8, height = 6, dpi = 120
  )

  # summary txt
  sum_file <- file.path(out_dir, sprintf("k%d_cluster_summary_seed%03d%s.txt", k, seed, label_tag))
  con <- file(sum_file, open = "wt")
  writeLines(sprintf("k means shap clustering report only k=%d seed=%d", k, seed), con)

  if (is.finite(ch_val) && is.finite(db_val)) {
    writeLines(sprintf("calinski harabasz=%.3f  davies bouldin=%.3f", ch_val, db_val), con)
  } else {
    writeLines("calinski harabasz n a  davies bouldin n a", con)
  }
  writeLines("", con)

  writeLines("cluster sizes", con)
  capture.output(print(sizes_dt), file = con, append = TRUE); writeLines("", con)

  writeLines("oof prediction summary by cluster", con)
  capture.output(print(pred_sum), file = con, append = TRUE); writeLines("", con)

  writeLines("true label asd ever told rate by cluster", con)
  capture.output(print(true_rate), file = con, append = TRUE); writeLines("", con)

  writeLines("age at asd diagnosis positives only", con)
  age_print <- copy(age_dx_tab_print)
  for (j in c("pct_missing_age", "pct_le_3", "pct_le_5", "pct_le_8", "pct_gt_8")) {
    age_print[[j]] <- round(100 * age_print[[j]], 2)
  }
  setnames(
    age_print,
    old = c("pct_missing_age", "pct_le_3", "pct_le_5", "pct_le_8", "pct_gt_8"),
    new = c("% missing age", "% ≤3y", "% ≤5y", "% ≤8y", "% >8y")
  )
  capture.output(print(age_print), file = con, append = TRUE)
  writeLines("", con)

  writeLines(sprintf("top %d signed mean shap per cluster with category", top_n), con)
  top_print <- top_by_cluster[order(cluster, -abs(mean_shap))][
    , feature := truncate_for_print(feature_pretty)
  ][
    , .(feature, cluster, mean_shap, category)
  ]
  capture.output(print(top_print), file = con, append = TRUE); writeLines("", con)

  writeLines(sprintf("top %d enriched binary features per cluster lift greater than one fisher p value shown", top_n), con)
  enrich_print <- enriched[order(cluster, -lift)][
    , feature := truncate_for_print(feature_pretty)
  ][
    , .(feature, cluster, prev_cluster, prev_overall, lift, p_fisher, mean_shap, category)
  ]
  capture.output(print(enrich_print), file = con, append = TRUE); writeLines("", con)

  writeLines(sprintf("top %d depleted binary features per cluster lift less than one fisher p value shown", top_n), con)
  deplete_print <- depleted[order(cluster, lift)][
    , feature := truncate_for_print(feature_pretty)
  ][
    , .(feature, cluster, prev_cluster, prev_overall, lift, p_fisher, mean_shap, category)
  ]
  capture.output(print(deplete_print), file = con, append = TRUE); writeLines("", con)

  writeLines("continuous feature summary by cluster mean median q25 q75", con)
  cont_print <- cont_long[order(feature, cluster)][
    , feature := truncate_for_print(feature_pretty)
  ][
    , .(feature, cluster, mean, median, q25, q75, category)
  ]
  capture.output(print(head(cont_print, 200)), file = con, append = TRUE)

  if (save_csv) {
    writeLines("\ncsv tables saved alongside plots\n", con)
  } else {
    writeLines("\ncsv exports disabled enable by setting save_csv <- TRUE\n", con)
  }
  close(con)

  invisible(list(
    ch = ch_val, db = db_val,
    sizes = sizes_dt, pred_summary = pred_sum, true_rate = true_rate,
    age = age_dx_tab_print, top_signed = top_by_cluster,
    enriched = enriched, depleted = depleted, continuous = cont_long
  ))
}

# load labels and run
labels_path        <- file.path(lab_dir, sprintf("labels_k%d_seed%03d.csv", k, seed))
labels_winsor_path <- file.path(lab_dir, sprintf("labels_k%d_seed%03d_winsor.csv", k, seed))

labels_dt  <- fread(labels_path)
setnames(labels_dt,  c("id", "cluster"), c("row_id", "cluster"))

labels_w_dt <- fread(labels_winsor_path)
setnames(labels_w_dt, c("id", "cluster"), c("row_id", "cluster"))

m_norm <- read_ch_db_for_seed(k, seed)

res_norm   <- run_analysis(labels_dt,  label_tag = "",         ch_val = m_norm$ch, db_val = m_norm$db)
res_winsor <- run_analysis(labels_w_dt, label_tag = "_winsor", ch_val = NA_real_,  db_val = NA_real_)

cat(sprintf("done\nseed=%d\nnormal ch=%.3f db=%.3f\nwinsor ch=n a db=n a\n",
            seed, res_norm$ch, res_norm$db))
