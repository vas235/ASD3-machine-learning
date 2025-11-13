library(ggplot2)
library(glmnet)
library(data.table)
library(grid)


#standard figure width
.FIG_WIDTH_IN  <- 7.2
.FIG_DPI       <- 300
.PAPER_BASE_PT <- 9
.PAPER_FONT_FAMILY <- "sans"

paper_theme <- function(base_size = .PAPER_BASE_PT,
                        base_family = .PAPER_FONT_FAMILY) {
  theme_minimal(base_size = base_size, base_family = base_family) +
    theme(
      plot.title       = element_text(face = "bold", margin = margin(b = 6)),
      plot.subtitle    = element_text(margin = margin(b = 6)),
      plot.title.position   = "plot",
      plot.caption          = element_text(size = rel(0.8), hjust = 0, lineheight = 1.1, margin = margin(t = 12)),
      plot.caption.position = "plot",
      axis.title       = element_text(),
      axis.text.x      = element_text(size = rel(0.95), margin = margin(t = 2)),
      axis.text.y      = element_text(size = rel(0.95), margin = margin(r = 2)),
      legend.title     = element_text(size = rel(0.95)),
      legend.text      = element_text(size = rel(0.9)),
      panel.grid.minor = element_blank(),
      panel.grid.major = element_line(linewidth = 0.3, colour = "grey80"),
      strip.text       = element_text(face = "bold", size = rel(0.95)),
      panel.spacing    = unit(8, "pt"),
      plot.margin      = unit(c(8, 18, 10, 8), "pt")
    )
}
theme_set(paper_theme())

# --- grayscale & symbol/linetype utilities ------------------------------

as_bw <- function(p) {
  p +
    scale_colour_grey(start = 0.2, end = 0.2, na.value = "black", guide = "legend") +
    scale_fill_grey(start = 0.95, end = 0.2, na.value = "grey70", guide = "none")
}

# reproducible linetype palette (so color never carries the meaning)
linetype_pal <- function(n) {
  base <- c("solid","dashed","dotted","dotdash","longdash","twodash")
  rep_len(base, n)
}

# point shapes with outlines (21–25 fillable; 1–6 stroked) -> readable in BW
shape_pal <- function(n) {
  base <- c(21, 22, 24, 25, 1, 3, 4, 5)
  rep_len(base, n)
}

# Consistent geoms
update_geom_defaults("point",   list(size = 1.8, stroke = 0.6))
update_geom_defaults("line",    list(linewidth = 0.4))
update_geom_defaults("segment", list(linewidth = 0.4))

# Pretty breaks helpers
short_breaks <- function(n = 6) function(x) pretty(x, n = n)
sx_pretty <- function(title = NULL, n = 6) scale_x_continuous(title, breaks = short_breaks(n))
sy_pretty <- function(title = NULL, n = 6) scale_y_continuous(title, breaks = short_breaks(n))

# wrap function for caption
wrap_caption <- function(text, width_chars = round(.FIG_WIDTH_IN * 18)) {
  if (is.null(text) || is.na(text) || !length(text)) return(text)
  lines <- strwrap(text, width = width_chars)  # returns a character vector
  paste(lines, collapse = "\n")
}

# Export helper: PNG (color) + EPS (grayscale, Cairo PS for fonts)
save_fig <- function(p, stem, aspect = 0.62, dpi = .FIG_DPI,
                     pad_top = 8, pad_right = 18, pad_bottom = 18, pad_left = 8,
                     write_png = TRUE, write_eps = TRUE,
                     eps_force_bw = TRUE,
                     eps_family = NULL  # e.g., "Arial" or "Helvetica"; NULL lets Cairo pick
) {
  w <- .FIG_WIDTH_IN
  h <- w * aspect

  # wrap caption text and ensure it renders inside the figure
  cap <- if (!is.null(p$labels$caption)) p$labels$caption else NULL
  if (!is.null(cap)) p <- p + labs(caption = wrap_caption(cap))

  p <- p +
    coord_cartesian(clip = "off") +
    theme(
      plot.caption.position = "plot",
      plot.margin = unit(c(pad_top, pad_right, pad_bottom, pad_left), "pt")
    )

  # 1) Color PNG (presentation/review)
  if (isTRUE(write_png)) {
    ggsave(
      filename = paste0(stem, ".png"),
      plot     = p,
      width    = w, height = h, units = "in", dpi = dpi
    )
  }

  # 2) Grayscale EPS (print/line art), Cairo PS avoids the postscript/sans error
  if (isTRUE(write_eps)) {
    p_eps <- if (eps_force_bw) as_bw(p) else p
    ggsave(
      filename = paste0(stem, ".eps"),
      plot     = p_eps,
      width    = w, height = h, units = "in",
      device   = grDevices::cairo_ps
    )
  }
}


## =============================================================================
## Your analysis + standardized plotting/exports
## =============================================================================

(objs <- load("2016_2023_ml_registry.RData"))

# metrics and scoring
msr_list <- mlr3::msrs(c("classif.auc", "classif.acc"))
score_dt <- mlr3resampling::score(bmr, msr_list)
str(score_dt[, .(period)])

# add percent accuracy
score_dt[, percent_accuracy := 100 * classif.acc]
score_dt[, table(task_id, algorithm)]

# task to analyze
task_name <- "all__all.288"

# subset to all folds combined
score_some <- score_dt[task_id == task_name & train.groups == "all"]

# summary stats for accuracy and auc
stats_some <- dcast(
  score_some,
  algorithm ~ .,
  list(mean, sd, length),
  value.var = c("percent_accuracy", "classif.auc")
)[order(percent_accuracy_mean)]

# use ordered factor for plotting
score_some[, algorithm := factor(algorithm, stats_some$algorithm)]

# -----------------------------------------------------------------------------
# plot all points for accuracy
# -----------------------------------------------------------------------------
gg <- ggplot() +
  ggtitle("Model Accuracy by Algorithm for Full Feature Set") +
  geom_point(
    aes(percent_accuracy, algorithm),
    shape = 1,
    data = score_some
  ) +
  xlab("Accuracy (%)") +
  ylab("Algorithm") +
  labs(caption = "Mean cross-validated accuracy for each algorithm trained on the full feature set. Ridge regression (cv_glmnet) and xgboost achieved the highest mean accuracy, while decision tree and nearest-neighbor models performed comparably.")

save_fig(gg, "plots/all_features", aspect = 0.38)

# -----------------------------------------------------------------------------
# plot summary with mean and sd for accuracy
# -----------------------------------------------------------------------------
stats_some[, algorithm := factor(algorithm, stats_some$algorithm)]
gg <- ggplot() +
  ggtitle("Model Accuracy by Algorithm, 2016–2023 NSCH Sample") +
  geom_segment(
    aes(
      percent_accuracy_mean + percent_accuracy_sd, algorithm,
      xend = percent_accuracy_mean - percent_accuracy_sd, yend = algorithm
    ),
    data = stats_some
  ) +
  geom_point(
    aes(percent_accuracy_mean, algorithm),
    shape = 1,
    data = stats_some
  ) +
  geom_text(
    aes(
      percent_accuracy_mean, algorithm,
      label = sprintf("%.2f±%.2f", percent_accuracy_mean, percent_accuracy_sd)
    ),
    vjust = 1.5,
    hjust = 0,
    check_overlap = TRUE,   # prevent collisions
    data = stats_some
  ) +
  xlab("Accuracy") + 
  labs(caption = "Comparison of mean cross-validated accuracy across five machine-learning algorithms (xgboost, ridge regression [cv_glmnet], decision tree [rpart], k-nearest neighbors, and featureless baseline). Points show mean accuracy; bars represent ±1 SD.")

save_fig(gg, "plots/all_features_stats", aspect = 0.48)

# -----------------------------------------------------------------------------
# roc curves per fold
# -----------------------------------------------------------------------------
roc_dt_list <- list()
roc_points_list <- list()

for (row_i in seq_len(nrow(score_some))) {
  score_row <- score_some[row_i]
  pred_obj  <- score_row$prediction[[1]]
  prob_vec  <- pred_obj$data$prob[, "Yes"]

  roc_dt <- data.table(WeightedROC::WeightedROC(
    prob_vec,
    ifelse(pred_obj$data$truth == "Yes", 1, 0)
  ))[, prev.thresh := c(-Inf, threshold[-.N])][]

  pred_point <- roc_dt[prev.thresh < 0.5 & 0.5 < threshold]
  if (nrow(pred_point) != 1) stop("more than one pred point")

  meta_dt <- score_row[, .(algorithm, test.fold)]
  meta_dt[, CurveID := row_i]

  roc_points_list[[row_i]] <- data.table(meta_dt, pred_point)
  roc_dt_list[[row_i]]     <- data.table(meta_dt, roc_dt)
}

roc_dt     <- rbindlist(roc_dt_list,     use.names = TRUE, fill = TRUE)
roc_points <- rbindlist(roc_points_list, use.names = TRUE, fill = TRUE)

roc_dt[,     algorithm := factor(algorithm)]
roc_points[, algorithm := factor(algorithm, levels = levels(roc_dt$algorithm))]

roc_breaks <- seq(0, 1, by = 0.2)

alg_lvls <- levels(roc_dt$algorithm)

gg <- ggplot() +
  ggtitle("Receiver Operating Characteristic (ROC) Curves for All Algorithms") +
  geom_path(aes(FPR, TPR, color = algorithm, linetype = algorithm, group = CurveID),
            linewidth = 0.5, data = roc_dt) +
  scale_linetype_manual(values = linetype_pal(length(alg_lvls))) +
  coord_equal() +
  scale_x_continuous("False Positive Rate", breaks = roc_breaks) +
  scale_y_continuous("True Positive Rate", breaks = roc_breaks) +
  labs(caption = "ROC curves showing overall discrimination performance across five algorithms trained on the full dataset: xgboost, ridge regression (cv_glmnet), rpart, nearest neighbors, and featureless baseline. The diagonal line represents chance performance (no discrimination). Curves that rise farther above the diagonal indicate higher sensitivity and specificity.")

save_fig(gg, "plots/all_features_roc", aspect = 0.85)

gg_point <- gg +
  ggtitle("ROC Curves with Operating Points at Threshold 0.5") +
  geom_point(aes(FPR, TPR, color = algorithm, shape = algorithm),
             fill = "white", stroke = 0.6, data = roc_points) +
  scale_shape_manual(values = shape_pal(length(levels(roc_points$algorithm)))) +  # <-- was missing '+'
  scale_x_continuous("False Positive Rate") +
  scale_y_continuous("True Positive Rate") +
  labs(caption = "ROC curves showing overall discrimination performance across five algorithms trained on the full dataset: xgboost, ridge regression (cv_glmnet), rpart, nearest neighbors, and featureless baseline. The diagonal line represents chance performance (no discrimination). Curves that rise farther above the diagonal indicate higher sensitivity and specificity. The point marks each model–fold’s operating position at probability threshold 0.5 (the step where prev.thresh < 0.5 < threshold).")


save_fig(gg_point, "plots/all_features_roc_point", aspect = 0.85)

# ---- fresh zoom build (no coord_equal inherited) ----
gg_zoom <- ggplot() +
  ggtitle("ROC Curve Detail at High Specificity") +
  facet_wrap("test.fold", ncol = 5, labeller = label_both) +
  geom_path(
    aes(FPR, TPR, color = algorithm, linetype = algorithm, group = CurveID),
    linewidth = 0.5,
    data = roc_dt
  ) +
  geom_point(
    aes(FPR, TPR, color = algorithm, shape = algorithm),
    fill = "white", stroke = 0.6,
    data = roc_points
  ) +
  scale_linetype_manual(values = linetype_pal(length(levels(roc_dt$algorithm)))) +
  scale_shape_manual(values   = shape_pal(length(levels(roc_points$algorithm)))) +
  theme(panel.spacing = unit(2, "lines")) +
  # explicit limits & breaks (no coord_equal here)
  scale_x_continuous("False Positive Rate",
                     limits = c(0, 0.01),
                     breaks = seq(0, 0.01, by = 0.005)) +
  scale_y_continuous("True Positive Rate",
                     limits = c(0, 0.5),
                     breaks = seq(0, 0.5, by = 0.1)) +
  labs(caption = "Magnified view of the ROC curve region emphasizing high-specificity performance. The plot highlights algorithmic differences in low false-positive zones relevant for identifying true ASD diagnoses.")

save_fig(gg_zoom, "plots/all_features_roc_zoom", aspect = 0.55)

# -----------------------------------------------------------------------------
# auc summary
# -----------------------------------------------------------------------------
gg <- ggplot() +
  ggtitle("Model Discrimination (AUC) by Algorithm, 2016–2023 NSCH Sample") +
  geom_segment(
    aes(
      classif.auc_mean + classif.auc_sd, algorithm,
      xend = classif.auc_mean - classif.auc_sd, yend = algorithm
    ),
    data = stats_some
  ) +
  geom_point(aes(classif.auc_mean, algorithm), shape = 1, data = stats_some) +
  geom_text(
    aes(
      classif.auc_mean, algorithm,
      hjust = ifelse(algorithm == "featureless", 0, 1),
      label = sprintf("%.4f±%.4f", classif.auc_mean, classif.auc_sd)
    ),
    vjust = 1.5,
    check_overlap = TRUE,   # prevent collisions
    data = stats_some
  ) +
  xlab("AUC") + 
  labs(caption = "Mean cross-validated area under the receiver-operating-characteristic curve (AUC) for each algorithm. Error bars indicate ±1 SD. Xgboost achieved the highest AUC, followed closely by ridge regression.")

save_fig(gg, "plots/all_features_auc", aspect = 0.48)

# -----------------------------------------------------------------------------
# feature importance for glmnet only
# -----------------------------------------------------------------------------
score_glmnet <- score_dt[algorithm %in% c("cv_glmnet", "featureless") & train.groups == "all"]

stats_glmnet <- dcast(
  score_glmnet,
  algorithm + task_id ~ .,
  list(mean, sd, length),
  value.var = c("percent_accuracy", "classif.auc")
)[order(percent_accuracy_mean)]

levs <- stats_glmnet[algorithm == "cv_glmnet", task_id]
score_glmnet[, features := factor(task_id, levs)]
stats_glmnet[, features := factor(task_id, levs)]

stats_glmnet[, algorithm := factor(algorithm)]
alg_lvls_g <- levels(factor(stats_glmnet$algorithm))

gg <- ggplot() +
  ggtitle("Survey Category Ablation Effects on Prediction Accuracy") +
  geom_segment(
    aes(
      x = percent_accuracy_mean + percent_accuracy_sd, y = features,
      xend = percent_accuracy_mean - percent_accuracy_sd, yend = features,
      color = algorithm, linetype = algorithm
    ),
    data = stats_glmnet
  ) +
  geom_point(
    aes(x = percent_accuracy_mean, y = features, color = algorithm, shape = algorithm),
    data = stats_glmnet, stroke = 0.6
  ) +
  scale_linetype_manual(values = linetype_pal(length(alg_lvls_g))) +
  scale_shape_manual(values   = shape_pal(length(alg_lvls_g))) +
  geom_text(
    aes(x = percent_accuracy_mean, y = features, color = algorithm,
        label = sprintf("%.2f±%.2f", percent_accuracy_mean, percent_accuracy_sd)),
    data = stats_glmnet[algorithm == "cv_glmnet"],
    vjust = -0.8, size = 2.9, fontface = "plain", check_overlap = TRUE
  ) +
  ylab("Survey Category and Condition (Not / Only)") +
  xlab("Mean Accuracy (%)") +
  labs(caption = "Accuracy of ridge regression models trained with each survey domain excluded (“not”) and trained using only that domain (“only”). “This Child’s Health” most strongly influenced accuracy in both directions; “Special Health Care Needs” had asymmetric impact.")

save_fig(gg, "plots/glmnet_category_importance", aspect = 1.10)

# -----------------------------------------------------------------------------
# ridge coefficients across all folds for glmnet train groups all
# -----------------------------------------------------------------------------
only_glmnet <- score_glmnet[task_id == task_name & algorithm == "cv_glmnet"]

# extract coefficients at lambda.min for each resample row
weight_dt_list <- vector("list", nrow(only_glmnet))
for (i in seq_len(nrow(only_glmnet))) {
  row <- only_glmnet[i]
  beta_mat <- as.matrix(row$learner[[1]]$model$glmnet.fit$beta)
  vars     <- rownames(beta_mat)
  lam_min  <- row$learner[[1]]$model$lambda.min
  j        <- match(lam_min, row$learner[[1]]$model$glmnet.fit$lambda)
  w <- if (!is.na(j)) beta_mat[, j, drop = TRUE] else rep(NA_real_, length(vars))
  weight_dt_list[[i]] <- data.table(
    test.fold = row$test.fold,
    variable  = vars,
    weight    = w
  )
}
weight_dt <- rbindlist(weight_dt_list, use.names = TRUE, fill = TRUE)

# start of renaming section---------------------------------------------------
map_dir   <- "variable_name_conversion_maps"
map_files <- file.path(map_dir, sprintf("nsch_%d_topical.do.var.csv", 2023:2016))
map_dt    <- rbindlist(lapply(map_files, function(f) fread(f, select = c("variable", "desc"))),
                       use.names = TRUE, fill = TRUE)
map_dt    <- map_dt[!duplicated(variable)]

vars_scan <- map_dt$variable[order(nchar(map_dt$variable), decreasing = TRUE)]
desc_scan <- map_dt$desc[order(nchar(map_dt$variable), decreasing = TRUE)]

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

weight_dt[, display_name := vapply(variable, rename_feature, character(1))]
# end of renaming section---------------------------------------------------

# order variables by mean absolute weight across folds
ord <- weight_dt[
  , .(mean_abs_weight = mean(abs(weight), na.rm = TRUE)),
  by = display_name
][order(-mean_abs_weight)]
weight_dt[, variable_short := factor(display_name, levels = ord$display_name)]

# export mean weights table
fwrite(
  weight_dt[, .(mean_weight = mean(weight, na.rm = TRUE)), by = display_name][order(-abs(mean_weight))],
  "plots/glmnet_feature_importance.csv"
)

# limit the plot to top 10
plot_top_n <- 10
top_names <- head(ord$display_name, plot_top_n)
weight_dt_plot <- weight_dt[display_name %in% top_names]
weight_dt_plot[, variable_short := factor(display_name, levels = top_names)]

# plot one point per fold per variable
gg <- ggplot(weight_dt_plot) +
  ggtitle("Top Linear Predictors of Reported ASD Diagnosis (Ridge Regression)") +
  ylab("Survey Variable") +
  geom_vline(xintercept = 0, color = "grey50") +
  geom_point(aes(weight, variable_short), shape = 1) +
  scale_x_continuous("Coefficient Estimate") +
  labs(caption = "Average coefficients from 10-fold cross-validated ridge regression models, ordered by average absolute coefficient. Positive coefficients indicate higher odds of ASD diagnosis. Features primarily reflect health and service-need indicators.")

save_fig(gg, "plots/glmnet_feature_importance", aspect = 0.75)

# -----------------------------------------------------------------------------
# labels for groups which are based on year periods
# -----------------------------------------------------------------------------
period_labels <- c(
  "1" = "2016–2017",
  "2" = "2018–2019",
  "3" = "2020–2021",
  "4" = "2022–2023"
)

score_all <- score_dt[
  task_id == task_name & algorithm %in% c("featureless", "cv_glmnet")
]

stats_all <- dcast(
  score_all,
  algorithm + train.groups + test.group ~ .,
  list(mean, sd, length),
  value.var = c("percent_accuracy", "classif.auc")
)[order(percent_accuracy_mean)]

stats_all[, algorithm := factor(algorithm)]
alg_lvls_s <- levels(factor(stats_all$algorithm))

gg <- ggplot() +
  ggtitle("Algorithmic Fairness Across Survey Years (SOAK Analysis)") +
  facet_grid(. ~ test.group, labeller = as_labeller(period_labels), scales = "free_x") +
  # mean ± sd bar and point
  geom_segment(
    aes(
      x = percent_accuracy_mean + percent_accuracy_sd, y = train.groups,
      xend = percent_accuracy_mean - percent_accuracy_sd, yend = train.groups,
      color = algorithm, linetype = algorithm
    ),
    data = stats_all
  ) +
  geom_point(
    aes(x = percent_accuracy_mean, y = train.groups, color = algorithm, shape = algorithm),
    data = stats_all, stroke = 0.6
  ) +
  scale_linetype_manual(values = linetype_pal(length(alg_lvls_s))) +
  scale_shape_manual(values   = shape_pal(length(alg_lvls_s))) +
  # VALUE LABELS: split into two layers to avoid collisions
  geom_text(
    aes(x = percent_accuracy_mean, y = train.groups, color = algorithm,
        label = sprintf("%.2f±%.2f", percent_accuracy_mean, percent_accuracy_sd)),
    data = stats_all[algorithm == "cv_glmnet"],
    vjust = -1.0, size = 2.9, fontface = "plain", check_overlap = TRUE
  ) +
  geom_text(
    aes(x = percent_accuracy_mean, y = train.groups, color = algorithm,
        label = sprintf("%.2f±%.2f", percent_accuracy_mean, percent_accuracy_sd)),
    data = stats_all[algorithm == "featureless"],
    vjust = 1.6, size = 2.5, fontface = "plain", 
    hjust = 0,
    nudge_x = 0.0, check_overlap = TRUE
  ) +
  # X axis: hard cap on label count + drop overlaps
  scale_x_continuous(
    "Accuracy (%)",
    n.breaks = 5
  ) +
  guides(x = guide_axis(check.overlap = TRUE)) +
  ylab("Training/Test Condition") +
  labs(caption = "Accuracy of ridge regression models by two-year survey periods (2016–2023) under SOAK conditions. Temporal stability was consistent across periods, with minor fluctuations corresponding to survey cycle differences.")

save_fig(gg, "plots/SOAK_year_periods", aspect = 0.55)


# -----------------------------------------------------------------------------
# confusion matrices at chosen FNR targets (glmnet, train groups = all)
# -----------------------------------------------------------------------------
conf_dt_list <- list()
target_fnrs <- c(0.1, 0.2, 0.5)

for (i in seq_len(nrow(score_dt))) {
  row <- score_dt[i]
  if (row$task_id != task_name) next
  if (row$train.groups != "all") next
  if (row$algorithm != "cv_glmnet") next
  pred <- row$prediction[[1]]
  if (is.null(pred)) next

  dt <- pred$data
  prob <- dt$prob[, "Yes"]
  truth <- dt$truth

  roc <- data.table(WeightedROC::WeightedROC(
    prob,
    as.integer(truth == "Yes")
  ))
  roc[, FNR := 1 - TPR]

  for (tfnr in target_fnrs) {
    idx <- which.min(abs(roc$FNR - tfnr))
    tau <- roc$threshold[idx]

    predicted <- factor(ifelse(prob >= tau, "Yes", "No"), levels = c("Yes", "No"))
    cm <- table(Truth = truth, Prediction = predicted)
    cm_dt <- as.data.table(as.table(cm))
    setnames(cm_dt, old = "Freq", new = "N", skip_absent = TRUE)
    cm_dt[, `:=`(
      algorithm = row$algorithm,
      Fold = row$test.fold,
      TargetFNR = tfnr
    )]
    conf_dt_list[[length(conf_dt_list) + 1]] <- cm_dt
  }
}

conf_all <- rbindlist(conf_dt_list, use.names = TRUE, fill = TRUE)

conf_sums <- conf_all[
  , .(Count = sum(N, na.rm = TRUE)),
  by = .(TargetFNR, algorithm, Truth, Prediction)
]

# tidy factors for consistent layout
conf_sums[, Truth := factor(Truth, levels = c("Yes", "No"))]
conf_sums[, Prediction := factor(Prediction, levels = c("Yes", "No"))]
conf_sums[, algorithm := factor(algorithm)]
conf_sums[, TargetFNR := factor(TargetFNR, levels = target_fnrs)]

# rank 1..4 within each facet; ties collapse (dense) but still in 1..4
conf_sums[, Rank := frank(Count, ties.method = "dense"), by = TargetFNR]
# ensure 1..4 factor for mapping
conf_sums[, Rank4 := factor(Rank, levels = 1:4)]
# label color for contrast: darker tiles -> white text
conf_sums[, label_col := ifelse(Rank >= 3, "white", "black")]

# four carefully spaced blues; prints to 4 greys in EPS via as_bw()
blue4 <- c("#dee8ff", "#9bbcff", "#4f83ff", "#1e3a8a")

gg <- ggplot(conf_sums, aes(x = Prediction, y = Truth)) +
  geom_tile(aes(fill = Rank4), color = "white") +
  geom_text(aes(label = Count, colour = label_col), size = rel(1.1), check_overlap = TRUE) +
  scale_fill_manual(values = blue4, guide = "none") +
  scale_colour_identity(guide = "none") +
  facet_wrap(~TargetFNR, nrow = 1) +
  labs(
    title = "Confusion Matrices for Selected Probability Thresholds",
    caption = "Predicted versus observed ASD diagnosis across thresholds (0.1, 0.2, and 0.5). Each panel displays counts for true/false positives and negatives, illustrating trade-offs between sensitivity and specificity.",
    x = "Predicted Class", y = "True label"
  )

save_fig(gg, "plots/confusion_matrixes", aspect = 0.35)

