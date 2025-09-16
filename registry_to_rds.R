library(data.table)

# define the registry directory
reg_dir <- "2016_2023_ml_registry"

# load registry object
reg_obj <- readRDS(file.path(reg_dir, "registry.rds"))

# extract slurm accounting argument
sacct_arg <- reg_obj$status[1, paste0("-j", sub("_.*", "", batch.id))]

# get job accounting details from slurm
sacct_dt <- slurm::sacct(sacct_arg)

# load batchtools registry
reg <- batchtools::loadRegistry(reg_dir)

# print the status of the jobs
print(batchtools::getStatus(reg = reg))

# get completed job table with learner and task ids
jobs_after <- batchtools::getJobTable(reg = reg)[, `:=`(
  learner_id = sapply(algo.pars, function(dt) dt[["learner_id"]]),
  task_id    = sapply(prob.pars,  function(dt) dt[["task_id"]])
)]

# join slurm data with job table
usage_long <- jobs_after[sacct_dt,
  .(hours, megabytes, learner_id, task_id),
  on = .(job.id = task)
][is.finite(megabytes)][order(megabytes)]

# compute total hours and aggregate data
sum(usage_long$hours) / 4

usage_wide <- dcast(
  usage_long,
  learner_id + task_id ~ .,
  list(min, median, max, length),
  value.var = c("hours", "megabytes")
)

# print summary tables
options(width = 150)
usage_wide[order(megabytes_max), .(
  learner_id, task_id,
  megabytes_min, megabytes_median, megabytes_max, megabytes_length
)]
usage_wide[order(hours_max), .(
  learner_id, task_id,
  hours_min, hours_median, hours_max, hours_length
)]

# display error counts and completed job times
table(jobs_after$error)
jobs_after[!is.na(error), .(error, task_id, learner_id)]
jobs_after[!is.na(done), .(time.running, task_id, learner_id)]

# extract completed jobs without errors
ids <- jobs_after[!is.na(done) & is.na(error), job.id]

# minimal safe prints keep glmnet and xgboost drop others
only_keep_glmnet_coef <- function(entry) {
  tag_val <- tryCatch(entry$id, error = function(e) NULL)
  tag_str <- if (!is.null(tag_val) && length(tag_val) == 1 && !is.na(tag_val) && nzchar(tag_val))
    paste0(" id=", tag_val) else ""

  model_obj <- entry$learner_state$model

  # keep glmnet as is
  if (inherits(model_obj, "cv.glmnet")) {
    cat("[keep][glmnet]", tag_str, "\n")
    return(entry)
  }

  # xgboost direct booster
  if (inherits(model_obj, "xgb.Booster")) {
    cat("[keep][xgb:direct]", tag_str, "\n")
    return(entry)
  }

  # xgboost via learner inside list
  if (is.list(model_obj) && "learner" %in% names(model_obj) && inherits(model_obj$learner, "LearnerClassifXgboost")) {
    lrn <- model_obj$learner
    booster <- NULL
    booster <- tryCatch(lrn$model, error = function(e) NULL)
    if (!inherits(booster, "xgb.Booster")) {
      booster <- tryCatch(lrn$state$model, error = function(e) NULL)
    }
    if (inherits(booster, "xgb.Booster")) {
      entry$learner_state$model <- booster
      cat("[keep][xgb:from_learner]", tag_str, "\n")
      return(entry)
    } else {
      entry$learner_state$model <- list(learner = lrn)
      cat("[keep][xgb:learner_only]", tag_str, "\n")
      return(entry)
    }
  }

  # scan top level list elements for a booster
  if (is.list(model_obj)) {
    boosters <- Filter(function(z) inherits(z, "xgb.Booster"), model_obj)
    if (length(boosters) >= 1L) {
      entry$learner_state$model <- boosters[[1L]]
      cat("[keep][xgb:booster_in_list]", tag_str, "\n")
      return(entry)
    }
    cat("[drop][other:list]", tag_str, "\n")
  } else {
    cat("[drop][other:", paste(class(model_obj), collapse = "|"), "]", tag_str, "\n", sep = "")
  }

  # drop others predictions remain
  entry$learner_state$model <- NULL
  return(entry)
}

bmr <- mlr3batchmark::reduceResultsBatchmark(
  ids,
  reg = reg,
  store_backends = FALSE,
  fun = only_keep_glmnet_coef
)

out_RData <- paste0(reg_dir, ".RData")
save(bmr, file = out_RData)

print("Analysis complete. Results saved.")
