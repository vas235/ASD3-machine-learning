library(data.table)

# define the registry directory
reg_dir <- "2016_2023_fairness_soak_registry"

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
usage_long <- jobs_after[
  sacct_dt,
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

# keep glmnet models only remove others
only_keep_glmnet_coef <- function(entry) {
  model_obj <- entry$learner_state$model
  if (!inherits(model_obj, "cv.glmnet")) {
    entry$learner_state$model <- NULL
  } else {
    print("found something")
  }
  entry
}

bmr <- mlr3batchmark::reduceResultsBatchmark(
  ids,
  reg = reg,
  store_backends = FALSE,
  fun = only_keep_glmnet_coef
)

out_rdata <- paste0(reg_dir, ".RData")
save(bmr, file = out_rdata)

print("analysis complete results saved")
