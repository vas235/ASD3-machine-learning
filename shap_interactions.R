library(batchtools)
library(data.table)
library(xgboost)
library(mlr3)
library(mlr3resampling)

# user settings
task_name <- "all__all.288"
reg_dir <- "2016_2023_ml_registry"
soak_path <- "2016_2023_SOAK.csv"
shap_csv_path <- "xgboost_shap.csv"  # produced by get_shap.R aggregated oof per row
out_dir <- "plots"
top_k_bases <- 10  # number of base variables for interaction set s

dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

# step 0 load shap csv aggregated per row to rank base variables
shap_agg <- fread(shap_csv_path)
stopifnot("row_id" %in% names(shap_agg))
feature_cols_all <- setdiff(names(shap_agg), "row_id")

# step 1 pretty name map also authoritative base variable list
map_dir <- "variable_name_conversion_maps"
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
      pre <- if (pos > 1L) substr(x, 1L, pos - 1L) else ""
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

bases <- vars_scan
get_base <- function(name) {
  hit <- bases[startsWith(name, paste0(bases, "_")) | name == bases]
  if (length(hit)) hit[1L] else sub("_[^_]+$", "", name)
}

family_dt <- data.table(
  variable = feature_cols_all,
  family = vapply(feature_cols_all, get_base, character(1))
)
families <- unique(family_dt$family)

# step 2 collapsed importance to choose top bases
collapse_family <- function(cols) {
  vals <- rowSums(abs(as.matrix(shap_agg[, ..cols])), na.rm = TRUE)
  list(mean_abs = mean(vals, na.rm = TRUE), median_abs = median(vals, na.rm = TRUE))
}

importance_list <- lapply(families, function(fam) {
  cols <- family_dt[family == fam, variable]
  s <- collapse_family(cols)
  data.table(family = fam, mean_abs_shap = s$mean_abs, median_abs_shap = s$median_abs)
})

importance_collapsed <- rbindlist(importance_list)
setorder(importance_collapsed, -mean_abs_shap)
top_bases <- importance_collapsed$family[seq_len(min(top_k_bases, nrow(importance_collapsed)))]

cat("Top bases for interactions:\n")
print(top_bases)

# step 3 build oof fold map from registry same as get shap but no predcontrib
reg <- loadRegistry(reg_dir)
job_table <- getJobTable(reg = reg)

safe_get <- function(lst, nm) {
  v <- tryCatch(lst[[nm]], error = function(e) NULL)
  if (is.null(v) || length(v) == 0) NA_character_ else as.character(v[[1]])
}

job_table[, learner_id := vapply(algo.pars, function(x) safe_get(x, "learner_id"), FUN.VALUE = character(1))]
job_table[, task_id := vapply(prob.pars, function(x) safe_get(x, "task_id"), FUN.VALUE = character(1))]

xgb_jobs <- job_table[
  is.na(error) & !is.na(done) &
    learner_id == "classif.xgboost" &
    task_id == task_name,
  .(job.id, repl)
][order(repl)]

stopifnot(nrow(xgb_jobs) > 0)

load(paste0(reg_dir, ".RData"))  # loads bmr
stopifnot(exists("bmr"))

score_dt <- as.data.table(mlr3resampling::score(bmr, mlr3::msrs("classif.acc")))
bmr_xgb <- score_dt[
  task_id == task_name & algorithm == "xgboost",
  .(test.group, test.fold, iteration, prediction)
]
stopifnot(nrow(bmr_xgb) > 0)

get_row_ids <- function(pred) {
  rid <- tryCatch(pred$row_ids, error = function(e) NULL)
  if (is.null(rid)) {
    d <- tryCatch(pred$data, error = function(e) NULL)
    if (!is.null(d) && "row_ids" %in% names(d)) rid <- d$row_ids
  }
  if (is.null(rid)) stop("Prediction missing row_ids")
  as.integer(rid)
}

bmr_xgb[, rows := lapply(prediction, get_row_ids)]
setorder(bmr_xgb, test.group, test.fold, iteration)
bmr_xgb[, idx := .I]

stopifnot(nrow(bmr_xgb) == nrow(xgb_jobs))
xgb_jobs[, idx := .I]

fold_map <- merge(
  xgb_jobs[, .(idx, job.id, repl)],
  bmr_xgb[, .(idx, test.group, test.fold, iteration, rows, prediction)],
  by = "idx", sort = TRUE
)

cat("Mapped ", nrow(fold_map), " folds for interactions. First 5:\n", sep = "")
print(fold_map[1:5, .(repl, test.group, test.fold, iteration, n_rows = lengths(rows))])

# step 4 load data once
soak_dt <- fread(soak_path, stringsAsFactors = TRUE)
setnames(
  soak_dt,
  gsub(
    "['.]",
    "",
    gsub("[$]", "USD", gsub("[\\[\\],:;+?()/<> =-]", "_", names(soak_dt), perl = TRUE))
  )
)

# helper indices of features whose base is in chosen top bases
indices_for_selected <- function(feats, bases_vec) {
  feat_bases <- vapply(feats, get_base, character(1))
  which(feat_bases %in% bases_vec)
}

# step 5 accumulate mean absolute interactions over all rows per fold no batching
s_names_master <- NULL
s_family_master <- NULL
accum_mat <- NULL
total_rows <- 0L

for (i in seq_len(nrow(fold_map))) {
  job_id <- fold_map$job.id[i]
  row_idx <- fold_map$rows[[i]]

  res <- loadResult(job_id, reg = reg)

  model_slot <- res$learner_state$model
  booster <- NULL
  if (is.list(model_slot) && "learner" %in% names(model_slot) && inherits(model_slot$learner, "LearnerClassifXgboost")) {
    booster <- tryCatch(model_slot$learner$model, error = function(e) NULL)
    if (!inherits(booster, "xgb.Booster")) {
      booster <- tryCatch(model_slot$learner$state$model, error = function(e) NULL)
    }
  } else if (inherits(model_slot, "xgb.Booster")) {
    booster <- model_slot
  }
  if (!inherits(booster, "xgb.Booster")) stop("No xgb.Booster found interactions for job ", job_id)

  feats <- res$learner_state$feature_names
  if (is.null(feats) || !length(feats)) stop("Missing feature_names interactions for job ", job_id)

  idx_selected <- indices_for_selected(feats, top_bases)
  if (!length(idx_selected)) next

  x_dt <- as.data.table(soak_dt[row_idx, ..feats])
  for (nm in feats) {
    if (!is.numeric(x_dt[[nm]])) {
      if (is.logical(x_dt[[nm]])) {
        x_dt[[nm]] <- as.integer(x_dt[[nm]])
      } else if (is.factor(x_dt[[nm]])) {
        x_dt[[nm]] <- as.numeric(as.character(x_dt[[nm]]))
      } else {
        x_dt[[nm]] <- suppressWarnings(as.numeric(x_dt[[nm]]))
      }
    }
  }

  n_rows <- nrow(x_dt)
  p_cols <- length(feats)

  if (is.null(s_names_master)) {
    s_names_master <- feats[idx_selected]
    s_family_master <- vapply(s_names_master, get_base, character(1))
    s_count <- length(s_names_master)
    accum_mat <- matrix(0, nrow = s_count, ncol = s_count)
  } else {
    current_s_names <- feats[idx_selected]
    if (!identical(current_s_names, s_names_master)) {
      idx_map <- match(s_names_master, current_s_names)
      if (anyNA(idx_map)) stop("selected s features differ across folds and cannot be aligned")
    }
  }

  # one full batch call per fold
  dtest <- xgb.DMatrix(as.matrix(x_dt))
  interaction_arr <- predict(booster, dtest, predinteraction = TRUE)  # n by p+1 by p+1
  interaction_arr <- interaction_arr[, 1:p_cols, 1:p_cols, drop = FALSE]  # drop bias

  current_s_names <- feats[idx_selected]
  if (!identical(current_s_names, s_names_master)) {
    idx_map <- match(s_names_master, current_s_names)
    interaction_arr_s <- interaction_arr[, idx_selected[idx_map], idx_selected[idx_map], drop = FALSE]
  } else {
    interaction_arr_s <- interaction_arr[, idx_selected, idx_selected, drop = FALSE]
  }

  # accumulate sum of absolute phi_ij over all rows of this fold
  accum_mat <- accum_mat + apply(abs(interaction_arr_s), c(2, 3), sum)
  total_rows <- total_rows + n_rows
}

if (is.null(accum_mat) || total_rows == 0L) {
  stop("no interaction data accumulated aborting")
}

mean_abs_interaction <- accum_mat / as.numeric(total_rows)

# step 6 build feature level top partner csv exclude self and same family
fam_vec <- s_family_master
s_count <- length(s_names_master)
partner_rows <- vector("list", s_count)

for (ii in seq_len(s_count)) {
  same_family_idx <- which(fam_vec == fam_vec[ii])
  pool_idx <- setdiff(seq_len(s_count), c(ii, same_family_idx))
  if (!length(pool_idx)) {
    partner_rows[[ii]] <- data.table(
      primary = s_names_master[ii],
      primary_display = rename_feature(s_names_master[ii]),
      interaction_partner = NA_character_,
      partner_display = NA_character_,
      mean_abs_interaction = NA_real_,
      share_of_total_interaction = NA_real_
    )
    next
  }
  row_vals <- mean_abs_interaction[ii, pool_idx, drop = TRUE]
  j_idx <- pool_idx[which.max(row_vals)]
  top_val <- mean_abs_interaction[ii, j_idx]
  total_val <- sum(mean_abs_interaction[ii, setdiff(seq_len(s_count), c(ii, same_family_idx))], na.rm = TRUE)
  share_val <- if (is.finite(total_val) && total_val > 0) as.numeric(top_val / total_val) else NA_real_
  partner_rows[[ii]] <- data.table(
    primary = s_names_master[ii],
    primary_display = rename_feature(s_names_master[ii]),
    interaction_partner = s_names_master[j_idx],
    partner_display = rename_feature(s_names_master[j_idx]),
    mean_abs_interaction = as.numeric(top_val),
    share_of_total_interaction = share_val
  )
}

partner_map <- rbindlist(partner_rows, use.names = TRUE, fill = TRUE)
setorder(partner_map, -mean_abs_interaction)

fwrite(partner_map, file.path(out_dir, "xgboost_shap_interaction_partners.csv"))

cat(
  "Wrote interaction partners CSV (feature-level).\n",
  " -", file.path(out_dir, "xgboost_shap_interaction_partners.csv"), "\n",
  sep = ""
)
