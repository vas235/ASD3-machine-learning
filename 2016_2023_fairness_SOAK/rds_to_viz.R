# =============================================================================
# SOAK plots — standardized paper style (single-width, anti-overlap/anti-clip)
# =============================================================================
library(data.table)
library(ggplot2)
library(mlr3)
library(stringr)  # for str_wrap
library(scales)   # for comma() and number_format()
library(grid)

# -----------------------------
# Standardized style block
# -----------------------------
dir.create("plots", showWarnings = FALSE, recursive = TRUE)

## ---------- standardized paper style (single-width, dual-output) -----------
.FIG_WIDTH_IN       <- 7.2
.FIG_DPI            <- 300
.PAPER_BASE_PT      <- 9
.PAPER_FONT_FAMILY  <- "sans"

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

# BW-safe utils (for EPS output)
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

update_geom_defaults("point",   list(size = 1.8, stroke = 0.6))
update_geom_defaults("line",    list(linewidth = 0.4))
update_geom_defaults("segment", list(linewidth = 0.4))

short_breaks <- function(n = 6) function(x) pretty(x, n = n)
sx_pretty <- function(title = NULL, n = 6) scale_x_continuous(title, breaks = short_breaks(n))
sy_pretty <- function(title = NULL, n = 6) scale_y_continuous(title, breaks = short_breaks(n))

wrap_caption <- function(text, width_chars = round(.FIG_WIDTH_IN * 18)) {
  if (is.null(text) || is.na(text) || !length(text)) return(text)
  paste(strwrap(text, width = width_chars), collapse = "\n")
}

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


# -----------------------------
# Load data/registry
# -----------------------------
load("2016_2023_fairness_soak_registry.RData")

data <- fread("2016_2023_fairness_SOAK.csv", stringsAsFactors = TRUE)
setnames(
  data,
  tolower(gsub("['.]", "",
               gsub("[$]", "USD",
                    gsub("[\\[\\],:;+?()/<> =-]", "_", names(data), perl = TRUE))))
)
data[["k2q35a_yes"]] <- factor(data[["k2q35a_yes"]], levels = c(0, 1), labels = c("No", "Yes"))

fairness_vars <- c("race7", "povlev4", "sex_fairness", "hhlanguage_fairness", "instype_fairness")

# Scores
msr_list <- msrs(c("classif.auc", "classif.acc"))
score_dt <- mlr3resampling::score(bmr, msr_list)
score_dt[, percent.accuracy := 100 * classif.acc]

# Robust parse of task_id -> group_var + tag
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

# Group sizes (N)
group_counts_all <- rbindlist(lapply(fairness_vars, function(var) {
  if (var %in% names(data)) {
    tmp <- data[!is.na(get(var)), .N, by = var]
    setnames(tmp, var, "test.group")
    tmp[, `:=`(group_var = var, target = "k2q35a_yes")]
    tmp
  } else NULL
}), fill = TRUE)
setnames(group_counts_all, "N", "group_N")

score_dt <- merge(score_dt, group_counts_all,
                  by = c("group_var", "test.group", "target"), all.x = TRUE)



# ----- titles & captions (placeholders; exactly 6 items) -----
fig_titles <- c(
  "Algorithmic Fairness Across Race/Ethnicity Subgroups (SOAK Analysis)",
  "Algorithmic Fairness by Household Income (SOAK Analysis)",
  "Algorithmic Fairness by Sex (SOAK Analysis)",
  "Algorithmic Fairness by Home Language (SOAK Analysis)",
  "Algorithmic Fairness by Health Insurance Type (SOAK Analysis)"
)

fig_captions <- c(
  "Accuracy of ridge regression models trained and tested within and across race/ethnicity subgroups using the SOAK framework. Error bars represent ±1 SD. Performance was stable across groups; a modest difference appeared for American Indian/Alaska Native children.",
  "Comparison of model accuracy across Federal Poverty Level (FPL) categories. Accuracy increases steadily with income, indicating slight performance improvement in higher-income subgroups. Points represent mean cross-validated accuracy ±1 SD.",
  "Performance comparison of ridge regression models trained and tested separately for male and female subgroups. Female models achieved slightly higher accuracy across all configurations, though differences were modest. Error bars show ±1 SD.",
  "Accuracy of ridge regression models across language subgroups (English, Spanish, and Other) using the SOAK framework. Each point shows mean cross-validated accuracy ±1 SD for within-group (“same”), cross-group (“other”), and pooled (“all”) training and testing.",
  "Model performance across insurance categories (private only, public only, combined, or uninsured). Accuracy values reflect mean ±1 SD across folds. Private-only models achieved the highest accuracy, while mixed coverage and public-only models showed modestly lower values."
)

# -----------------------------
# SOAK summary plots (by fairness var)
# -----------------------------
for (idx in seq_along(fairness_vars)) {
  group_i <- fairness_vars[idx]

  subset_dt <- score_dt[group_var == group_i &
                          algorithm %in% c("cv_glmnet", "featureless")]

  if (nrow(subset_dt) == 0) next

  stats_dt <- dcast(
    subset_dt,
    algorithm + tag + train.groups + test.group + group_N ~ .,
    list(mean, sd),
    value.var = c("percent.accuracy", "classif.auc")
  )

  # Facet label text (optionally shorten one)
  stats_dt[, test.group.display := as.character(test.group)]
  if (group_i == "instype_fairness") {
    stats_dt[grepl("^Private\\s*only\\b", test.group.display, ignore.case = TRUE),
             test.group.display := "Private only"]
  }

  # Wrapped facet labels with sample size
  lab_tbl <- unique(stats_dt[, .(test.group.display, group_N)])
  name_wrapped <- str_wrap(lab_tbl$test.group.display, width = 16)
  facet_labs <- setNames(
    paste0(name_wrapped, "\nN = ", comma(lab_tbl$group_N)),
    lab_tbl$test.group.display
  )
  facet_labeller <- labeller(`test.group.display` = facet_labs)

  # Do we have featureless here?
  has_featureless <- any(stats_dt$algorithm == "featureless")
  
  # ---- facet layout controls (put before gg <- ggplot(...)) ----
  n_cols   <- 3L
  n_facets <- uniqueN(stats_dt$test.group.display)
  n_rows   <- ceiling(n_facets / n_cols)

  # Base layers (mean ± sd bar, point)
  gg <- ggplot(stats_dt) +
    ggtitle(fig_titles[idx]) +
    facet_wrap(~ test.group.display,
               ncol = n_cols,
               labeller = facet_labeller,
               scales = "free_x") +
    theme(panel.spacing = unit(8, "pt")) +
    geom_segment(
      aes(x = percent.accuracy_mean + percent.accuracy_sd,
          xend = percent.accuracy_mean - percent.accuracy_sd,
          y = interaction(train.groups, tag),
          yend = interaction(train.groups, tag),
          color = algorithm)
    ) +
    geom_point(
      aes(x = percent.accuracy_mean,
          y = interaction(train.groups, tag),
          color = algorithm),
      shape = 1
    ) +
    labs(
      x = "Accuracy (%)",
      y = "Training/Test Condition within Subgroup",
      caption = fig_captions[idx]
    ) +
    # X axis: hard cap on tick labels to prevent crowding
    scale_x_continuous(
      breaks = pretty_breaks(n = 5),
      labels = number_format(accuracy = 0.1, trim = TRUE),
      expand = expansion(mult = c(0.06, 0.06))
    ) +
    guides(x = guide_axis(check.overlap = TRUE)) +
    geom_text(
      aes(x = percent.accuracy_mean, y = interaction(train.groups, tag), color = algorithm,
          label = sprintf("%.2f±%.2f", percent.accuracy_mean, percent.accuracy_sd)),
      vjust = -1.0, size = 2.9, check_overlap = TRUE
    )

  # Save (single paper width); aspect tuned for these panels
  save_fig(gg, paste0("plots/SOAK_", group_i), aspect = 0.55 * n_rows)
}


# -----------------------------
# Top-10 ridge coefficients (example slice)
# -----------------------------
# Subset rows for the target model slice
glmnet_subset <- score_dt[
  algorithm == "cv_glmnet" &
    group_var == "race7" &
    train.groups == "same" &
    tag == "full" &
    grepl("^American\\s+Indian\\s+or\\s+Alaska\\s+Native", test.group, ignore.case = TRUE)
]
stopifnot(nrow(glmnet_subset) > 0, uniqueN(glmnet_subset$test.fold) == 10L)

# Extract coefficients at lambda.min per resample row
coef_list <- vector("list", nrow(glmnet_subset))
for (i in seq_len(nrow(glmnet_subset))) {
  row <- glmnet_subset[i]
  beta_mat <- as.matrix(row$learner[[1]]$model$glmnet.fit$beta)
  vars     <- rownames(beta_mat)
  lam_min  <- row$learner[[1]]$model$lambda.min
  j        <- match(lam_min, row$learner[[1]]$model$glmnet.fit$lambda)
  w <- if (!is.na(j)) beta_mat[, j, drop = TRUE] else rep(NA_real_, length(vars))
  coef_list[[i]] <- data.table(test.fold = row$test.fold, variable = vars, weight = w)
}
coef_dt_all <- rbindlist(coef_list, use.names = TRUE, fill = TRUE)

# Average replicates within fold × variable
coef_dt <- coef_dt_all[, .(weight = mean(weight, na.rm = TRUE)), by = .(test.fold, variable)]

# Pretty-name map (one level up from this folder)
map_dir   <- file.path("..", "variable_name_conversion_maps")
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

coef_dt[, display_name := vapply(variable, rename_feature, character(1))]

# Rank by mean |coef|
ord <- coef_dt[
  , .(mean_abs_weight = mean(abs(weight), na.rm = TRUE)),
  by = display_name
][order(-mean_abs_weight)]

plot_top_n <- 10
top_names <- head(ord$display_name, plot_top_n)
coef_dt_plot <- coef_dt[display_name %in% top_names]
coef_dt_plot[, variable_short := factor(display_name, levels = top_names)]

gg_top10 <- ggplot(coef_dt_plot) +
  ggtitle("Top Predictors of ASD Diagnosis among American Indian/Alaska Native Children") +
  ylab("Predictor Variable") +
  geom_vline(xintercept = 0, color = "grey50") +
  geom_point(aes(weight, variable_short), shape = 1) +
  xlab("Coefficient Estimate") +
  labs(caption = "Features are ordered by mean absolute coefficient across the 10 CV folds; each dot is the fold-specific coefficient averaged across 10 replications. Values are in log-odds. We include this model-specific ranking because the AI/AN group shows slightly better accuracy when trained on itself in Figure 6.")

save_fig(gg_top10, "plots/glmnet_feature_importance_AI_AN", aspect = 0.75)
