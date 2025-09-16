library(data.table)
library(ggplot2)
library(mlr3)
library(stringr)  # for str_wrap
library(scales)   # for comma and number_format

# load benchmark
load("2016_2023_fairness_soak_registry.RData")

# load main dataset
data <- fread("2016_2023_fairness_SOAK.csv", stringsAsFactors = TRUE)
setnames(
  data,
  tolower(gsub("['.]", "", gsub("[$]", "USD", gsub("[\\[\\],:;+?()/<> =-]", "_", names(data), perl = TRUE))))
)
data[["k2q35a_yes"]] <- factor(data[["k2q35a_yes"]], levels = c(0, 1), labels = c("No", "Yes"))

# fairness group variables
fairness_vars <- c("race7", "povlev4", "sex_fairness", "hhlanguage_fairness", "instype_fairness")

# get scores
msr_list <- msrs(c("classif.auc", "classif.acc"))
score_dt <- mlr3resampling::score(bmr, msr_list)
score_dt[, percent.accuracy := 100 * classif.acc]

# parse task id robust
score_dt[, c("group_var", "tag") := {
  parts <- strsplit(task_id, "_")
  rbindlist(lapply(parts, function(p) {
    list(
      paste(p[2:(length(p) - 1)], collapse = "_"),
      p[length(p)]
    )
  }))
}]
score_dt[, target := "k2q35a_yes"]

# compute group sizes
group_counts_all <- rbindlist(lapply(fairness_vars, function(var) {
  if (var %in% names(data)) {
    tmp <- data[!is.na(get(var)), .N, by = var]
    setnames(tmp, var, "test.group")
    tmp[, `:=`(group_var = var, target = "k2q35a_yes")]
    return(tmp)
  }
  NULL
}), fill = TRUE)
setnames(group_counts_all, "N", "group_N")

# merge counts into scores
score_dt <- merge(score_dt, group_counts_all, by = c("group_var", "test.group", "target"), all.x = TRUE)

# output directory
dir.create("plots", showWarnings = FALSE)

# loop over fairness group vars
for (group_i in fairness_vars) {
  subset_dt <- score_dt[
    group_var == group_i &
      algorithm %in% c("cv_glmnet", "featureless")
  ]
  if (nrow(subset_dt) == 0) next

  stats_dt <- dcast(
    subset_dt,
    algorithm + tag + train.groups + test.group + group_N ~ .,
    list(mean, sd),
    value.var = c("percent.accuracy", "classif.auc")
  )

  # display only facet name so we can shorten one label
  stats_dt[, test.group.display := as.character(test.group)]
  if (group_i == "instype_fairness") {
    stats_dt[
      grepl("^Private\\s*only\\b", test.group.display, ignore.case = TRUE),
      test.group.display := "Private only"
    ]
  }

  # wrapped facet labels with n on a new line
  lab_tbl <- unique(stats_dt[, .(test.group.display, group_N)])
  name_wrapped <- str_wrap(lab_tbl$test.group.display, width = 16)
  facet_labs <- setNames(
    paste0(name_wrapped, "\nN = ", comma(lab_tbl$group_N)),
    lab_tbl$test.group.display
  )
  facet_labeller <- labeller(`test.group.display` = facet_labs)

  gg <- ggplot(stats_dt, aes(
    x = percent.accuracy_mean,
    y = interaction(train.groups, tag),
    color = algorithm
  )) +
    geom_segment(
      aes(
        xend = percent.accuracy_mean - percent.accuracy_sd,
        x = percent.accuracy_mean + percent.accuracy_sd,
        yend = interaction(train.groups, tag)
      ),
      size = 0.5
    ) +
    geom_point(shape = 1) +
    geom_text(
      aes(
        label = sprintf("%.2f±%.2f", percent.accuracy_mean, percent.accuracy_sd),
        hjust = ifelse(algorithm == "featureless", 0, 0.5)
      ),
      vjust = 1.5,
      size = 3
    ) +
    facet_grid(. ~ test.group.display, labeller = facet_labeller, scales = "free_x") +
    labs(
      title = paste0("SOAK Accuracy: k2q35a_yes × ", group_i),
      x = "Percent Accuracy (mean ± SD)",
      y = "Training Group + Sampling"
    ) +
    theme_bw() +
    scale_x_continuous(
      breaks = scales::pretty_breaks(n = 3),
      labels = scales::number_format(accuracy = 0.1, trim = TRUE),
      expand = expansion(mult = c(0.06, 0.06))
    ) +
    theme(
      strip.text.x    = element_text(size = 9, lineheight = 0.95),
      axis.text.x     = element_text(size = 8),
      panel.spacing.x = grid::unit(0.9, "cm")
    )

  # figure width depends on number of facets
  n_facets <- length(unique(stats_dt$test.group))
  plot_width <- max(12, 2.6 * n_facets)

  ggsave(
    filename = paste0("plots/SOAK_", group_i, ".png"),
    plot = gg,
    width = plot_width,
    height = 4.5,
    units = "in",
    dpi = 200
  )
}

# top 10 ridge coefficients for race7 ai an train same tag full

# subset rows for the target model
glmnet_subset <- score_dt[
  algorithm == "cv_glmnet" &
  group_var == "race7" &
  train.groups == "same" &
  tag == "full" &
  grepl("^American\\s+Indian\\s+or\\s+Alaska\\s+Native", test.group, ignore.case = TRUE)
]
stopifnot(nrow(glmnet_subset) > 0, uniqueN(glmnet_subset$test.fold) == 10L)

# extract coefficients at lambda min per resample row
coef_list <- vector("list", nrow(glmnet_subset))
for (i in seq_len(nrow(glmnet_subset))) {
  row <- glmnet_subset[i]
  beta_mat <- as.matrix(row$learner[[1]]$model$glmnet.fit$beta)
  vars <- rownames(beta_mat)
  lam_min <- row$learner[[1]]$model$lambda.min
  j <- match(lam_min, row$learner[[1]]$model$glmnet.fit$lambda)
  w <- if (!is.na(j)) beta_mat[, j, drop = TRUE] else rep(NA_real_, length(vars))
  coef_list[[i]] <- data.table(test.fold = row$test.fold, variable = vars, weight = w)
}
coef_dt_all <- rbindlist(coef_list, use.names = TRUE, fill = TRUE)

# average replicates within fold and variable
coef_dt <- coef_dt_all[, .(weight = mean(weight, na.rm = TRUE)), by = .(test.fold, variable)]

# pretty name map one level up
map_dir <- file.path("..", "variable_name_conversion_maps")
map_files <- file.path(map_dir, sprintf("nsch_%d_topical.do.var.csv", 2023:2016))
map_dt <- rbindlist(
  lapply(map_files, function(f) fread(f, select = c("variable", "desc"))),
  use.names = TRUE, fill = TRUE
)[!duplicated(variable)]
vars_scan <- map_dt$variable[order(nchar(map_dt$variable), decreasing = TRUE)]
desc_scan <- map_dt$desc[order(nchar(map_dt$variable),   decreasing = TRUE)]

rename_feature <- function(x) {
  for (k in seq_along(vars_scan)) {
    v <- vars_scan[k]
    pos <- regexpr(v, x, fixed = TRUE)[1L]
    if (pos != -1L) {
      pre <- if (pos > 1L) substr(x, 1L, pos - 1L) else ""
      post <- substr(x, pos + nchar(v), nchar(x))
      if (nchar(post) > 0L) {
        post <- sub("_", " = ", post, fixed = TRUE)
        post <- gsub("_", " ", post, fixed = TRUE)
      }
      return(paste0(pre, desc_scan[k], post))
    }
  }
  gsub("_", " ", x, fixed = TRUE)
}

coef_dt[, display_name := vapply(variable, rename_feature, character(1))]

# rank by mean absolute coefficient across folds
ord <- coef_dt[
  , .(mean_abs_weight = mean(abs(weight), na.rm = TRUE)),
  by = display_name
][order(-mean_abs_weight)]

# top 10 set
plot_top_n <- 10
top_names <- head(ord$display_name, plot_top_n)
coef_dt_plot <- coef_dt[display_name %in% top_names]
coef_dt_plot[, variable_short := factor(display_name, levels = top_names)]

# plot one signed dot per fold per feature
gg_top10 <- ggplot(coef_dt_plot) +
  ggtitle(
    sprintf("Top %d ridge coefficients (race7: AI/AN, train = same, tag = full)", plot_top_n),
    subtitle = "features ordered by mean absolute coefficient across 10 CV folds"
  ) +
  theme_bw() +
  theme(
    plot.title = element_text(size = 14, face = "bold"),
    axis.text.y = element_text(size = 10),
    axis.text.x = element_text(size = 10, angle = 45, hjust = 1),
    panel.grid.major = element_line(linewidth = 0.5, linetype = "solid", colour = "grey80"),
    plot.caption = element_text(hjust = 0, margin = margin(t = 8)),
    plot.caption.position = "panel"
  ) +
  geom_vline(xintercept = 0, color = "grey50") +
  geom_point(aes(weight, variable_short), shape = 1) +
  scale_x_continuous("coefficient (log-odds)") +
  labs(caption = "top 10 by mean absolute coefficient at lambda min, labels use survey descriptions, one hot categories appear as label = category")

ggsave(
  "plots/glmnet_feature_importance_AI_AN.png",
  gg_top10, width = 15, height = 10, units = "in", dpi = 150
)
