library(batchtools)
library(data.table)
library(xgboost)
library(mlr3)
library(mlr3resampling)
library(ggplot2)
library(data.table)
library(grid)



task_name     <- "all__all.288"
reg_dir       <- "2016_2023_ml_registry"
soak_path     <- "2016_2023_SOAK.csv"
out_dir       <- "plots"

dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

# try to reuse pre-existing shap data to avoid recomputation
shap_file <- "xgboost_shap.csv"
if (file.exists(shap_file)) {
  shap_data <- fread(shap_file)
  message("loaded shap values from ", shap_file)
  stopifnot(is.data.frame(shap_data), "row_id" %in% names(shap_data))
} else {
  # load job registry and build fold map only if computing shap
  reg <- loadRegistry(reg_dir)
  job_table <- getJobTable(reg = reg)

  safe_get <- function(lst, nm) {
    v <- tryCatch(lst[[nm]], error = function(e) NULL)
    if (is.null(v) || length(v) == 0) NA_character_ else as.character(v[[1]])
  }

  job_table[, learner_id := vapply(algo.pars, function(x) safe_get(x, "learner_id"), FUN.VALUE = character(1))]
  job_table[, task_id    := vapply(prob.pars,  function(x) safe_get(x, "task_id"),    FUN.VALUE = character(1))]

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

  cat("mapped ", nrow(fold_map), " folds. first 5:\n", sep = "")
  print(fold_map[1:5, .(repl, test.group, test.fold, iteration, n_rows = lengths(rows))])

  # load raw data and normalize names
  soak_dt <- fread(soak_path)
  setnames(
    soak_dt,
    gsub(
      "['.]",
      "",
      gsub("[$]", "USD", gsub("[\\[\\],:;+?()/<> =-]", "_", names(soak_dt), perl = TRUE))
    )
  )

  # shap per fold (oof) via xgboost treeshap
  parts <- vector("list", nrow(fold_map))

  for (i in seq_len(nrow(fold_map))) {
    job_id  <- fold_map$job.id[i]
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
    if (!inherits(booster, "xgb.Booster")) stop("no xgb.Booster found for job ", job_id)

    feats <- res$learner_state$feature_names
    if (is.null(feats) || !length(feats)) stop("missing feature_names for job ", job_id)

    missing_feats <- setdiff(feats, names(soak_dt))
    if (length(missing_feats)) stop("data missing features: ", paste(missing_feats, collapse = ", "))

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

    dtest <- xgb.DMatrix(as.matrix(x_dt))

    shap_mat <- predict(booster, dtest, predcontrib = TRUE, approxcontrib = FALSE)
    if (ncol(shap_mat) != length(feats) + 1L) {
      stop(sprintf("job %s: shap columns (%d) != features+1 (%d)", job_id, ncol(shap_mat), length(feats) + 1L))
    }
    colnames(shap_mat) <- c(feats, "BIAS")

    # additivity check
    m_margin <- predict(booster, dtest, outputmargin = TRUE)
    ok <- all.equal(
      rowSums(shap_mat[, -ncol(shap_mat), drop = FALSE]) + shap_mat[, "BIAS"],
      as.numeric(m_margin),
      tolerance = 1e-6
    )
    if (!isTRUE(ok)) stop("shap additivity check failed: ", ok)

    parts[[i]] <- cbind(
      data.table(
        row_id = row_idx,
        test.group = fold_map$test.group[i],
        test.fold  = fold_map$test.fold[i],
        iteration  = fold_map$iteration[i]
      ),
      as.data.table(shap_mat)[, ..feats]  # drop bias in stored table
    )
  }

  # combine to oof shap and collapse repeats
  shap_oof <- rbindlist(parts, use.names = TRUE)

  rep_counts <- shap_oof[, .N, by = row_id][, .N, by = N][order(N)]
  print(rep_counts)

  feature_cols <- setdiff(names(shap_oof), c("row_id", "test.group", "test.fold", "iteration"))
  shap_data <- shap_oof[, lapply(.SD, mean), by = row_id, .SDcols = feature_cols]
  setorder(shap_data, row_id)

  fwrite(shap_data, shap_file)
  cat("oof shap (aggregated) written for ", nrow(shap_data), " children and ",
      ncol(shap_data) - 1, " feature shap columns\n", sep = "")
}



## ================== COLLAPSED IMPORTANCE + PLOT ==================

# load feature -> pretty-name map
map_dir   <- "variable_name_conversion_maps"
map_files <- file.path(map_dir, sprintf("nsch_%d_topical.do.var.csv", 2023:2016))
map_dt    <- rbindlist(lapply(map_files, function(f) fread(f, select = c("variable", "desc"))),
                       use.names = TRUE, fill = TRUE)
map_dt    <- map_dt[!duplicated(variable)]  # 2023 is always prioritized
vars_scan <- map_dt$variable[order(nchar(map_dt$variable), decreasing = TRUE)]
desc_scan <- map_dt$desc[order(nchar(map_dt$variable),   decreasing = TRUE)]

rename_feature <- function(x) {
  for (k in seq_along(vars_scan)) {
    v <- vars_scan[k]
    pos <- regexpr(v, x, fixed = TRUE)[1L]
    if (pos != -1L) {
      pre  <- if (pos > 1L) substr(x, 1L, pos - 1L) else ""
      post <- substr(x, pos + nchar(v), nchar(x))
      if (nchar(post) > 0L) {
        post <- sub("_", " = ", post, fixed = TRUE)
        post <- gsub("_", " ", post,  fixed = TRUE)
      }
      return(paste0(pre, desc_scan[k], post))
    }
  }
  gsub("_", " ", x, fixed = TRUE)
}

# robust base-variable detection using pretty-name map
bases <- vars_scan
get_base <- function(name) {
  hit <- bases[startsWith(name, paste0(bases, "_")) | name == bases]
  if (length(hit)) hit[1L] else sub("_[^_]+$", "", name)
}

feat_cols_all <- setdiff(names(shap_data), "row_id")
family_dt <- data.table(
  variable = feat_cols_all,
  family   = vapply(feat_cols_all, get_base, character(1))
)
families <- unique(family_dt$family)

collapse_family <- function(cols) {
  vals <- rowSums(abs(as.matrix(shap_data[, ..cols])), na.rm = TRUE)
  list(mean_abs = mean(vals, na.rm = TRUE), median_abs = median(vals, na.rm = TRUE))
}

imp_list <- lapply(families, function(fam) {
  cols <- family_dt[family == fam, variable]
  s <- collapse_family(cols)
  data.table(family = fam, mean_abs_shap = s$mean_abs, median_abs_shap = s$median_abs)
})
importance_collapsed <- rbindlist(imp_list)
importance_collapsed[, pct_total := 100 * mean_abs_shap / sum(mean_abs_shap)]
importance_collapsed[, display_name := vapply(family, rename_feature, character(1))]
setorder(importance_collapsed, -mean_abs_shap)
importance_collapsed[, variable_short := factor(display_name, levels = display_name)]

fwrite(
  importance_collapsed[, .(variable = family, display_name, mean_abs_shap, median_abs_shap, pct_total)],
  file.path(out_dir, "xgboost_feature_importance.csv")
)



# ---------- standardized paper style (single-width, dual-output) -----------
.FIG_WIDTH_IN  <- 7.2
.FIG_DPI       <- 300
.PAPER_BASE_PT <- 9
.PAPER_FONT_FAMILY <- "sans"

paper_theme <- function(base_size = .PAPER_BASE_PT,
                        base_family = .PAPER_FONT_FAMILY) {
  theme_minimal(base_size = base_size, base_family = base_family) +
    theme(
      plot.title            = element_text(face = "bold", margin = margin(b = 6)),
      plot.subtitle         = element_text(margin = margin(b = 6)),
      plot.title.position   = "plot",
      plot.caption          = element_text(size = rel(0.8), hjust = 0, lineheight = 1.1, margin = margin(t = 12)),
      plot.caption.position = "plot",
      axis.title            = element_text(),
      axis.text.x           = element_text(size = rel(0.95), margin = margin(t = 2)),
      axis.text.y           = element_text(size = rel(0.95), margin = margin(r = 2)),
      legend.title          = element_text(size = rel(0.95)),
      legend.text           = element_text(size = rel(0.9)),
      panel.grid.minor      = element_blank(),
      panel.grid.major      = element_line(linewidth = 0.3, colour = "grey80"),
      strip.text            = element_text(face = "bold", size = rel(0.95)),
      panel.spacing         = unit(8, "pt"),
      plot.margin           = unit(c(8, 18, 10, 8), "pt")
    )
}
theme_set(paper_theme())

# grayscale utilities (for EPS)
as_bw <- function(p) {
  p +
    scale_colour_grey(start = 0.2, end = 0.2, na.value = "black", guide = "legend") +
    scale_fill_grey(start = 0.95, end = 0.2, na.value = "grey70", guide = "none")
}
linetype_pal <- function(n) {
  base <- c("solid","dashed","dotted","dotdash","longdash","twodash")
  rep_len(base, n)
}
shape_pal <- function(n) {
  base <- c(21, 22, 24, 25, 1, 3, 4, 5)
  rep_len(base, n)
}

# geom defaults
update_geom_defaults("point",   list(size = 1.8, stroke = 0.6))
update_geom_defaults("line",    list(linewidth = 0.4))
update_geom_defaults("segment", list(linewidth = 0.4))

# axes helpers
short_breaks <- function(n = 6) function(x) pretty(x, n = n)
sx_pretty <- function(title = NULL, n = 6) scale_x_continuous(title, breaks = short_breaks(n))
sy_pretty <- function(title = NULL, n = 6) scale_y_continuous(title, breaks = short_breaks(n))

# caption wrapper (wider for single-width figs)
wrap_caption <- function(text, width_chars = round(.FIG_WIDTH_IN * 18)) {
  if (is.null(text) || is.na(text) || !length(text)) return(text)
  paste(strwrap(text, width = width_chars), collapse = "\n")
}

# dual-output saver: PNG color + EPS grayscale via Cairo PS
save_fig <- function(p, stem, aspect = 0.62, dpi = .FIG_DPI,
                     pad_top = 8, pad_right = 18, pad_bottom = 18, pad_left = 8,
                     write_png = TRUE, write_eps = TRUE,
                     eps_force_bw = TRUE,
                     eps_family = NULL) {
  w <- .FIG_WIDTH_IN
  h <- w * aspect

  cap <- if (!is.null(p$labels$caption)) p$labels$caption else NULL
  if (!is.null(cap)) p <- p + labs(caption = wrap_caption(cap))

  p <- p +
    coord_cartesian(clip = "off") +
    theme(
      plot.caption.position = "plot",
      plot.margin = unit(c(pad_top, pad_right, pad_bottom, pad_left), "pt")
    )

  if (isTRUE(write_png)) {
    ggsave(paste0(stem, ".png"), plot = p, width = w, height = h, units = "in", dpi = dpi)
  }
  if (isTRUE(write_eps)) {
    p_eps <- if (eps_force_bw) as_bw(p) else p
    ggsave(paste0(stem, ".eps"), plot = p_eps, width = w, height = h, units = "in",
           device = grDevices::cairo_ps)
  }
}



## ================== COLLAPSED IMPORTANCE + PLOT (style-safe) ==================

# limit the plot to top 10
plot_top_n <- 10
top_names <- head(importance_collapsed$display_name, plot_top_n)
importance_plot <- importance_collapsed[display_name %in% top_names]
# keep y-order consistent with the ranking
importance_plot[, variable_short := factor(display_name, levels = top_names)]

gg_imp <- ggplot(importance_plot) +
  ggtitle("Top Nonlinear Predictors of Reported ASD Diagnosis (XGBoost SHAP Values)") +
  geom_point(aes(x = mean_abs_shap, y = variable_short), shape = 1) +
  ylab("Survey Variable") +
  xlab("Mean |SHAP| Value") +
  labs(caption = "Mean absolute SHAP values from the xgboost model showing variable-level contributions to ASD prediction. Variables are grouped by original survey item. Higher SHAP values indicate greater overall influence on model output.")

# Export using the standardized saver (wraps caption, turns off panel clip, adds padding)
save_fig(gg_imp, file.path(out_dir, "xgboost_feature_importance"), aspect = 0.75)
