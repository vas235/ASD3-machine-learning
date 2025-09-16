library(data.table)
library(mlr3)
library(mlr3learners)
library(mlr3resampling)
library(mlr3batchmark)
library(batchtools)

# step 1 load dataset and feature metadata
data <- fread("2016_2023_fairness_SOAK.csv", stringsAsFactors = TRUE)
setnames(
  data,
  tolower(gsub("['.]", "", gsub("[$]", "USD", gsub("[\\[\\],:;+?()/<> =-]", "_", names(data), perl = TRUE))))
)
data[["k2q35a_yes"]] <- factor(data[["k2q35a_yes"]], levels = c(0, 1), labels = c("No", "Yes"))

category_vars <- fread("2016_2023_fairness_SOAK_categories.csv")
category_vars[, column_name := tolower(gsub("['.]", "", gsub("[$]", "USD", gsub("[\\[\\],:;+?()/<> =-]", "_", column_name, perl = TRUE))))]

# define soak variables and columns to remove per soak
soak_vars <- c("race7", "povlev4", "sex_fairness", "hhlanguage_fairness", "instype_fairness")
delete_cols <- list(
  race7 = c("sc_hispanic_r_hispanic", "sc_race_r_white", "sc_race_r_black", "sc_race_r_ai_an", "sc_race_r_asian", "sc_race_r_nh_pi"),
  povlev4 = c("fpl_i1"),
  sex_fairness = c("sc_sex_male"),
  hhlanguage_fairness = c("hhlanguage_english", "hhlanguage_spanish"),
  instype_fairness = c("instype_public_only", "instype_private_only", "instype_both")
)

omit_vars <- c("period", "fwc", "stratum", "hhid", "state", "fipsst", "year")

# step 2 define learner
learner <- lrn("classif.cv_glmnet", predict_type = "prob")

# step 3 create task list for both size strategies -1 is no downsampling 0 is downsampled
task_list <- list()

for (soak_var in soak_vars) {
  # remove all other soak vars and soak specific deletes from the data
  vars_to_remove <- setdiff(soak_vars, soak_var)
  delete_set <- unique(c(vars_to_remove, delete_cols[[soak_var]]))

  data_soak <- copy(data)[, !..delete_set]
  meta_soak <- category_vars[!column_name %in% delete_set]

  # build feature set drop target focal group var and the explicit omit list
  feature_cols <- setdiff(meta_soak$column_name, c("k2q35a_yes", soak_var, omit_vars))

  for (size_type in c(-1, 0)) {
    tag <- if (size_type == -1) "full" else "downsample"
    task_id <- paste0("soak_", soak_var, "_", tag)

    # avoid duplicate columns explicitly
    task_cols <- unique(c(soak_var, "k2q35a_yes", feature_cols))
    task_data <- data_soak[, ..task_cols]

    task <- TaskClassif$new(
      id = task_id,
      backend = task_data,
      target = "k2q35a_yes",
      extra = list(sizes = size_type)
    )
    task$col_roles$stratum <- c(soak_var, "k2q35a_yes")
    task$col_roles$group <- soak_var

    task_list[[task_id]] <- task
  }
}

# step 4 define resamplings per task with correct sizes setting
resampling_list <- lapply(task_list, function(task) {
  r <- mlr3resampling::ResamplingSameOtherCV$new()
  r$param_set$values$folds <- 10
  r$param_set$values$sizes <- task$extra$sizes
  r
})

# step 5 create benchmark grid
reg_bench_grid <- mlr3::benchmark_grid(
  tasks = task_list,
  learners = list(learner),
  resamplings = resampling_list
)

# step 6 setup registry
reg_dir <- "2016_2023_fairness_soak_registry"
unlink(reg_dir, recursive = TRUE)
reg <- batchtools::makeExperimentRegistry(
  file.dir = reg_dir,
  seed = 42,
  packages = "mlr3verse"
)

# step 7 run benchmark and submit jobs
mlr3batchmark::batchmark(reg_bench_grid, store_models = TRUE, reg = reg)

job_table <- batchtools::getJobTable(reg = reg)
chunks <- data.frame(job_table, chunk = 1)
batchtools::submitJobs(
  chunks,
  resources = list(
    walltime = 1 * 60 * 60,
    memory = 8000,
    ncpus = 1,
    ntasks = 1,
    chunks.as.arrayjobs = TRUE
  ),
  reg = reg
)

cat("fairness soak models with and without downsampling submitted successfully\n")
