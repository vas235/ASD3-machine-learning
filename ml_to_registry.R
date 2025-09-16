library(data.table)

print("start")

# step 1 load and clean category metadata
category_meta <- fread("2016_2023_SOAK_categories.csv")
category_meta[, column_name := gsub("['.]", "", gsub("[$]", "USD", gsub("[\\[\\],:;+?()/<> =-]", "_", column_name, perl = TRUE)))]
input_meta_dt <- category_meta[category != ""]
feature_names_list <- with(input_meta_dt, split(column_name, category))
feature_names_list[["all"]] <- input_meta_dt$column_name

# step 2 load main dataset
all_years <- fread("2016_2023_SOAK.csv", stringsAsFactors = TRUE)
setnames(all_years, gsub("['.]", "", gsub("[$]", "USD", gsub("[\\[\\],:;+?()/<> =-]", "_", names(all_years), perl = TRUE))))
all_years[["k2q35a_Yes"]] <- factor(all_years[["k2q35a_Yes"]], levels = c(0, 1), labels = c("No", "Yes"))

# step 3 task creation
omit_vars <- c("k2q35a_Yes", "period", "fwc", "stratum", "hhid", "state", "fipsst", "year")

task_list <- list()
for (category_name in names(feature_names_list)) {
  feature_names_vec <- intersect(feature_names_list[[category_name]], names(all_years))

  # full model task for all learners
  if (category_name == "all") {
    predictors <- setdiff(feature_names_vec, omit_vars)
    if (length(predictors) > 1) {
      task_id_full <- sprintf("all__all.%d", length(feature_names_vec))
      task_dt <- all_years[, c("period", "k2q35a_Yes", predictors), with = FALSE]
      setnames(task_dt, gsub("'", "", gsub("[$]", "USD", gsub("[],:;+?()/<> =[-]", "_", names(task_dt), perl = TRUE))))
      one_task <- mlr3::TaskClassif$new(task_id_full, task_dt, target = "k2q35a_Yes")
      one_task$col_roles$stratum <- c("period", "k2q35a_Yes")
      one_task$col_roles$group <- "period"
      task_list[[task_id_full]] <- one_task
    } else {
      cat("Skipping full model: too few predictors after omitting vars\n")
    }
  } else {
    # category only task for glmnet only
    predictors_cat <- setdiff(feature_names_vec, omit_vars)
    if (length(predictors_cat) > 1) {
      task_id_cat <- sprintf("glmnet__only_%s.%d", category_name, length(feature_names_vec))
      task_dt_cat <- all_years[, c("period", "k2q35a_Yes", predictors_cat), with = FALSE]
      setnames(task_dt_cat, gsub("'", "", gsub("[$]", "USD", gsub("[],:;+?()/<> =[-]", "_", names(task_dt_cat), perl = TRUE))))
      one_task_cat <- mlr3::TaskClassif$new(task_id_cat, task_dt_cat, target = "k2q35a_Yes")
      one_task_cat$col_roles$stratum <- c("period", "k2q35a_Yes")
      one_task_cat$col_roles$group <- "period"
      task_list[[task_id_cat]] <- one_task_cat
    } else {
      cat(sprintf("Skipping category-only task %s: too few predictors after omitting vars\n", category_name))
    }

    # ablation task for glmnet only
    ablated_vec <- intersect(setdiff(feature_names_list$all, feature_names_vec), names(all_years))
    predictors_ablation <- setdiff(ablated_vec, omit_vars)
    if (length(predictors_ablation) > 1) {
      task_id_ablation <- sprintf("glmnet__not_%s.%d", category_name, length(ablated_vec))
      task_dt_ablation <- all_years[, c("period", "k2q35a_Yes", predictors_ablation), with = FALSE]
      setnames(task_dt_ablation, gsub("'", "", gsub("[$]", "USD", gsub("[],:;+?()/<> =[-]", "_", names(task_dt_ablation), perl = TRUE))))
      one_task_ablation <- mlr3::TaskClassif$new(task_id_ablation, task_dt_ablation, target = "k2q35a_Yes")
      one_task_ablation$col_roles$stratum <- c("period", "k2q35a_Yes")
      one_task_ablation$col_roles$group <- "period"
      task_list[[task_id_ablation]] <- one_task_ablation
    } else {
      cat(sprintf("Skipping ablation task %s: too few predictors after omitting vars\n", category_name))
    }
  }
}

# step 4 learners and resampling setup
subtrain_valid_cv <- mlr3resampling::ResamplingIgnoreGroupCV$new()
subtrain_valid_cv$param_set$values$folds <- 5
same_other_cv <- mlr3resampling::ResamplingSameOtherCV$new()
same_other_cv$param_set$values$folds <- 10

knn_learner <- mlr3learners::LearnerClassifKKNN$new()
knn_learner$param_set$values$k <- paradox::to_tune(1, 20)
knn_learner$predict_type <- "prob"
knn_tuned <- mlr3tuning::auto_tuner(
  tuner = mlr3tuning::TunerGridSearch$new(),
  learner = knn_learner,
  resampling = subtrain_valid_cv,
  measure = mlr3::msr("classif.auc")
)
knn_tuned$id <- "classif.nearest_neighbors"

xgboost_learner <- mlr3learners::LearnerClassifXgboost$new()
xgboost_learner$param_set$values$eta <- paradox::to_tune(0.001, 1, log = TRUE)
xgboost_learner$param_set$values$nrounds <- paradox::to_tune(1, 100)
grid_search_5 <- mlr3tuning::TunerGridSearch$new()
grid_search_5$param_set$values$resolution <- 5
xgboost_learner$predict_type <- "prob"
xgboost_tuned <- mlr3tuning::auto_tuner(
  tuner = grid_search_5,
  learner = xgboost_learner,
  resampling = subtrain_valid_cv,
  measure = mlr3::msr("classif.auc")
)
xgboost_tuned$id <- "classif.xgboost"

glmnet_learner <- mlr3learners::LearnerClassifCVGlmnet$new()
glmnet_learner$param_set$values$alpha <- 0.0

# rpart and featureless learners
rpart_learner <- mlr3::LearnerClassifRpart$new()
fless_learner <- mlr3::LearnerClassifFeatureless$new()

(learner_list <- list(
  xgboost_tuned, knn_tuned,
  glmnet_learner, rpart_learner, fless_learner
))
for (i in seq_along(learner_list)) {
  learner_list[[i]]$predict_type <- "prob"
}

# step 5 benchmark grid
task_ids <- names(task_list)
ablation_tasks <- grep("^glmnet__not_", task_ids, value = TRUE)
category_only_tasks <- grep("^glmnet__only_", task_ids, value = TRUE)
full_model_tasks <- grep("^all__all", task_ids, value = TRUE)

glmnet_only <- learner_list[sapply(learner_list, function(lrn) inherits(lrn, "LearnerClassifCVGlmnet"))]
glmnet_tasks <- c(ablation_tasks, category_only_tasks)

reg_bench_grid <- mlr3::benchmark_grid(
  tasks = task_list[full_model_tasks],
  learners = learner_list,
  resamplings = same_other_cv
)
reg_bench_grid <- rbind(
  reg_bench_grid,
  mlr3::benchmark_grid(
    tasks = task_list[glmnet_tasks],
    learners = glmnet_only,
    resamplings = same_other_cv
  )
)

# step 6 submit to slurm via batchtools
reg_dir <- "2016_2023_ml_registry"
unlink(reg_dir, recursive = TRUE)
reg <- batchtools::makeExperimentRegistry(
  file.dir = reg_dir,
  seed = 1,
  packages = "mlr3verse"
)

# load existing registry to preserve already finished jobs, optional
# reg <- batchtools::loadRegistry(file.dir = reg_dir, writeable = TRUE)

mlr3batchmark::batchmark(
  reg_bench_grid, store_models = TRUE, reg = reg
)
(job_table <- batchtools::getJobTable(reg = reg))
chunks <- data.frame(job_table, chunk = 1)
batchtools::submitJobs(
  chunks,
  resources = list(
    walltime = 1.5 * 60 * 60,  # seconds
    memory = 8000,             # megabytes per cpu
    ncpus = 1,
    ntasks = 1,
    chunks.as.arrayjobs = TRUE
  ),
  reg = reg
)

print("Jobs submitted successfully")