library(data.table)

# settings
old_path <- "xgboost_shap(BACKUP).csv"
new_path <- "xgboost_shap.csv"
tol <- 1e-6

# load
old_dt <- fread(old_path)
new_dt <- fread(new_path)

stopifnot("row_id" %in% names(old_dt), "row_id" %in% names(new_dt))

# ensure same feature set
feat_a <- setdiff(names(old_dt), "row_id")
feat_b <- setdiff(names(new_dt), "row_id")
if (!setequal(feat_a, feat_b)) {
  cat("feature sets differ!\n")
  cat("only in old: ", paste(setdiff(feat_a, feat_b), collapse = ", "), "\n", sep = "")
  cat("only in new: ", paste(setdiff(feat_b, feat_a), collapse = ", "), "\n", sep = "")
  stop("column mismatch.")
}

# use the old file column order for comparison
feat_cols <- feat_a

# align rows by row_id and assert uniqueness
stopifnot(old_dt[, .N, by = row_id][, all(N == 1L)], new_dt[, .N, by = row_id][, all(N == 1L)])
setkey(old_dt, row_id)
setkey(new_dt, row_id)
if (!identical(old_dt$row_id, new_dt$row_id)) {
  common_ids <- intersect(old_dt$row_id, new_dt$row_id)
  if (length(common_ids) == 0L) stop("no overlapping row_id values.")
  if (length(common_ids) < nrow(old_dt) || length(common_ids) < nrow(new_dt)) {
    cat("warning: dropping rows not common to both files.\n")
  }
  old_dt <- old_dt[J(common_ids)]
  new_dt <- new_dt[J(common_ids)]
}

# reorder columns identically
old_dt <- old_dt[, c("row_id", feat_cols), with = FALSE]
new_dt <- new_dt[, c("row_id", feat_cols), with = FALSE]

# force numeric comparison
for (nm in feat_cols) {
  old_dt[[nm]] <- as.numeric(old_dt[[nm]])
  new_dt[[nm]] <- as.numeric(new_dt[[nm]])
}

# column wise max absolute differences and counts over tolerance
col_max <- vapply(feat_cols, function(nm) max(abs(old_dt[[nm]] - new_dt[[nm]]), na.rm = TRUE), numeric(1))
col_cnt <- vapply(feat_cols, function(nm) sum(abs(old_dt[[nm]] - new_dt[[nm]]) > tol, na.rm = TRUE), integer(1))

max_all <- max(col_max, na.rm = TRUE)
sum_all <- sum(col_cnt, na.rm = TRUE)

cat(sprintf("compared %d rows × %d features.\n", nrow(old_dt), length(feat_cols)))
cat(sprintf("global max |Δ| = %.3g\n", max_all))
cat(sprintf("cells with |Δ| > %.1e: %d\n", tol, sum_all))

if (sum_all == 0L) {
  cat("shap files match within tolerance.\n")
} else {
  cat("differences detected top 10 columns by max |Δ|:\n")
  print(head(sort(col_max, decreasing = TRUE), 10))
  diff_rows <- which(rowSums(as.data.table(lapply(feat_cols, function(nm) abs(old_dt[[nm]] - new_dt[[nm]]) > tol))) > 0)
  cat("example differing row_ids:\n")
  print(head(old_dt$row_id[diff_rows], 10))
}
