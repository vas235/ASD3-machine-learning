library(ggplot2)
library(glmnet)
library(data.table)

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

# plot all points for accuracy
gg <- ggplot() +
  ggtitle("Survey years 2016-2023 all 288 features, all 10 cross-validation folds") +
  theme(plot.margin = grid::unit(c(0, 1, 0, 0), "lines")) +
  geom_point(
    aes(percent_accuracy, algorithm),
    shape = 1,
    data = score_some
  ) +
  scale_x_continuous(
    "Percent correctly predicted labels in test set, one dot per train/test split",
    breaks = seq(96, 98, by = 0.1)
  )
print(gg)
png("plots/all_features.png", width = 8, height = 2, units = "in", res = 100)
print(gg)
dev.off()

# plot summary with mean and sd for accuracy
stats_some[, algorithm := factor(algorithm, stats_some$algorithm)]
gg <- ggplot() +
  ggtitle("Survey years 2016-2023 all 288 features, summary of 10 cross-validation folds") +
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
    data = stats_some
  ) +
  scale_x_continuous(
    "Percent correctly predicted labels in test set, mean±SD over 10 train/test splits",
    breaks = seq(96, 98, by = 0.1)
  )
png("plots/all_features_stats.png", width = 9, height = 2.5, units = "in", res = 100)
print(gg)
dev.off()

# roc curves per fold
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

roc_breaks <- seq(0, 1, by = 0.2)

gg <- ggplot() +
  ggtitle("Survey years 2016-2023 all 288 features,\nOne ROC curve per cross-validation fold") +
  geom_path(aes(FPR, TPR, color = algorithm, group = CurveID), data = roc_dt) +
  coord_equal() +
  scale_x_continuous("False Positive Rate", breaks = roc_breaks) +
  scale_y_continuous("True Positive Rate", breaks = roc_breaks)
png("plots/all_features_roc.png", width = 7, height = 6, units = "in", res = 100)
print(gg)
dev.off()

gg_point <- gg +
  geom_point(aes(FPR, TPR, color = algorithm), shape = 21, fill = "white", data = roc_points)
png("plots/all_features_roc_point.png", width = 7, height = 6, units = "in", res = 100)
print(gg_point)
dev.off()

gg_zoom <- gg_point +
  ggtitle("Survey years 2016-2023 all 288 features, zoom to show FPR/TPR of predictions") +
  theme(panel.spacing = grid::unit(2, "lines")) +
  facet_wrap("test.fold", ncol = 5, labeller = label_both) +
  scale_x_continuous("False Positive Rate", breaks = seq(0, 0.01, by = 0.005)) +
  scale_y_continuous("True Positive Rate", breaks = seq(0, 0.5, by = 0.1)) +
  coord_cartesian(xlim = c(0, 0.01), ylim = c(0, 0.5))
png("plots/all_features_roc_zoom.png", width = 10, height = 6, units = "in", res = 100)
print(gg_zoom)
dev.off()

# auc summary
gg <- ggplot() +
  ggtitle("Survey years 2016-2023 all 288 features, AUC over 10 cross-validation folds") +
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
    data = stats_some
  ) +
  scale_x_continuous("Area Under the test set ROC Curve, mean±SD over 10 train/test splits")
png("plots/all_features_auc.png", width = 8, height = 2.5, units = "in", res = 100)
print(gg)
dev.off()

# feature importance for glmnet only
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

gg <- ggplot() +
  ggtitle("Survey years 2016-2023, train on feature subsets,\nsummary of 10 cross-validation folds across all 4 year periods") +
  geom_segment(
    aes(
      percent_accuracy_mean + percent_accuracy_sd, features, color = algorithm,
      xend = percent_accuracy_mean - percent_accuracy_sd, yend = features
    ),
    data = stats_glmnet
  ) +
  geom_point(
    aes(percent_accuracy_mean, features, color = algorithm),
    shape = 1,
    data = stats_glmnet
  ) +
  geom_text(
    aes(
      percent_accuracy_mean, features, color = algorithm,
      label = sprintf("%.2f±%.2f", percent_accuracy_mean, percent_accuracy_sd)
    ),
    vjust = 1.5,
    hjust = 0,
    data = stats_glmnet[algorithm == "cv_glmnet"]
  ) +
  scale_x_continuous(
    "Percent correctly predicted labels in test set, mean±SD over 10 train/test splits * 4 year periods",
    breaks = seq(96, 98, by = 0.1)
  )
png("plots/glmnet_category_importance.png", width = 12, height = 15, units = "in", res = 100)
print(gg)
dev.off()





# ridge coefficients across all folds for glmnet train groups all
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
# Build mapping from yearly files (latest first)
map_dir   <- "variable_name_conversion_maps"
map_files <- file.path(map_dir, sprintf("nsch_%d_topical.do.var.csv", 2023:2016))
map_dt    <- rbindlist(lapply(map_files, function(f) fread(f, select = c("variable", "desc"))),
                       use.names = TRUE, fill = TRUE)
map_dt    <- map_dt[!duplicated(variable)]  # keep first occurrence (2023 wins)

# Prefer longer variable names first to avoid accidental partials
vars_scan <- map_dt$variable[order(nchar(map_dt$variable), decreasing = TRUE)]
desc_scan <- map_dt$desc[order(nchar(map_dt$variable), decreasing = TRUE)]

# Replace matched variable token with desc; next "_" -> "=", remaining "_" -> " "
rename_feature <- function(x) {
  for (k in seq_along(vars_scan)) {
    v <- vars_scan[k]
    pos <- regexpr(v, x, fixed = TRUE)[1L]
    if (pos != -1L) {
      pre  <- if (pos > 1L) substr(x, 1L, pos - 1L) else ""
      post <- substr(x, pos + nchar(v), nchar(x))
      if (nchar(post) > 0L) {
        post <- sub("_", " = ", post, fixed = TRUE)   # first underscore after desc
        post <- gsub("_", " ", post,  fixed = TRUE) # remaining underscores
      }
      return(paste0(pre, desc_scan[k], post))
    }
  }
  # fallback: prettify separators if no match
  gsub("_", " ", x, fixed = TRUE)
}

weight_dt[, display_name := vapply(variable, rename_feature, character(1))]
# end of remaing section---------------------------------------------------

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
# keep y-order consistent with ord (highest first)
weight_dt_plot[, variable_short := factor(display_name, levels = top_names)]


# plot one point per fold per variable
gg <- ggplot(weight_dt_plot) +
  ggtitle(
    sprintf("Top %d glmnet Ridge coefficients across CV folds", plot_top_n),
    subtitle = "Features are ordered by average absolute coefficient"
  ) +
  theme_bw() +
  theme(
    plot.title = element_text(size = 14, face = "bold"),
    axis.text.y = element_text(size = 10),
    axis.text.x = element_text(size = 10, angle = 45, hjust = 1),
    panel.grid.major = element_line(size = 0.5, linetype = "solid", colour = "grey80"),
    plot.caption = element_text(hjust = 0, margin = margin(t = 8)),  # left-justify
    plot.caption.position = "panel"                                   # align to plot left edge
  ) +
  geom_vline(xintercept = 0, color = "grey50") +
  geom_point(aes(weight, variable_short), shape = 1) +
  scale_x_continuous("Coefficient (log-odds)") +
  labs(caption = "Top 10 by mean absolute coefficient at lambda.min. Labels use survey descriptions; one-hot categories appear as Label = Category.")

png("plots/glmnet_feature_importance.png", width = 15, height = 10, units = "in", res = 100)
print(gg)
dev.off()





# labels for groups which are based on year periods
period_labels <- c(
  "1" = "2016-2017",
  "2" = "2018-2019",
  "3" = "2020-2021",
  "4" = "2022-2023"
)

# train on one year period and predict on another
score_all <- score_dt[task_id == task_name & algorithm %in% c("featureless", "cv_glmnet")]
ggplot() +
  geom_point(aes(percent_accuracy, train.groups, color = algorithm), shape = 1, data = score_all) +
  facet_grid(. ~ test.group, labeller = as_labeller(period_labels), scales = "free")

stats_all <- dcast(
  score_all,
  algorithm + train.groups + test.group ~ .,
  list(mean, sd, length),
  value.var = c("percent_accuracy", "classif.auc")
)[order(percent_accuracy_mean)]

gg <- ggplot() +
  ggtitle("Fix test group, train on same other all, summary of 10 cross-validation folds") +
  facet_grid(. ~ test.group, labeller = label_both, scales = "free") +
  geom_segment(
    aes(
      percent_accuracy_mean + percent_accuracy_sd, train.groups, color = algorithm,
      xend = percent_accuracy_mean - percent_accuracy_sd, yend = train.groups
    ),
    data = stats_all
  ) +
  geom_point(
    aes(percent_accuracy_mean, train.groups, color = algorithm),
    shape = 1,
    data = stats_all
  ) +
  geom_text(
    aes(
      percent_accuracy_mean, train.groups, color = algorithm,
      hjust = ifelse(algorithm == "featureless", 0, 0.5),
      label = sprintf("%.2f±%.2f", percent_accuracy_mean, percent_accuracy_sd)
    ),
    vjust = 1.5,
    data = stats_all
  ) +
  facet_grid(. ~ test.group, labeller = as_labeller(period_labels), scales = "free") +
  scale_x_continuous(
    "Percent correctly predicted labels in test set, mean±SD over 10 train/test splits",
    breaks = seq(96, 98, by = 0.2)
  )
png("plots/SOAK_year_periods.png", width = 12, height = 6, units = "in", res = 100)
print(gg)
dev.off()

# confusion matrices at chosen fnr targets glmnet train groups all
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

gg <- ggplot(conf_sums, aes(x = Prediction, y = Truth, fill = Count)) +
  geom_tile(color = "white") +
  geom_text(aes(label = Count), size = 4) +
  scale_fill_gradient(low = "white", high = "steelblue") +
  facet_wrap(~TargetFNR, nrow = 1) +
  theme_minimal() +
  labs(
    title = sprintf("Confusion Matrices at Target FNRs (glmnet, Task: %s)", task_name),
    subtitle = "FNR targets applied via ROC; counts summed across all CV folds",
    x = "Predicted Label", y = "True Label"
  ) +
  theme(
    plot.title = element_text(size = 14, face = "bold"),
    strip.text = element_text(size = 9),
    axis.text = element_text(size = 9),
    axis.title = element_text(size = 10)
  )

png("plots/confusion_matrixes.png", width = 12, height = 4, units = "in", res = 150)
print(gg)
dev.off()

# need to use some version of this to copy results to another directory
# system("cd /projects/genomic-ml/vas235 && unpublish_data nsch-ml-results || true && publish_data nsch-ml-results")
