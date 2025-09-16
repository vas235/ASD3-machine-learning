# Load necessary libraries
library(data.table)
library(dplyr)
library(tidyr)

# load the clean dataset (.rds) and category mapping (.csv)
clean_data <- readRDS("ml-2025/clean-data-2016-2023.rds")          # Load dataset
var_categories <- fread("ml-2025/asd3_nsch_var_categories.csv")    # Load variable-category mapping

# --- carry this column through all NA filters, export it later, then drop from main outputs ---
asd_age_col <- "k2q35a_1_years"
# ------------------------------------------------------------------------------------------------

##
## This section will impute the metro_yn variable
##

# convert metro_yn to character to safely assign new values
clean_data[, metro_yn := as.character(metro_yn)]

# define imputation map for only the affected states (TRUE = MSA, FALSE = Not MSA)
impute_as_metro <- c(
  "Alaska" = TRUE, "Arizona" = TRUE, "Connecticut" = TRUE, "Hawaii" = TRUE, "Maryland" = TRUE,
  "Massachusetts" = TRUE, "Maine" = FALSE, "Montana" = FALSE, "Nevada" = TRUE, "New Hampshire" = TRUE,
  "North Dakota" = FALSE, "South Dakota" = FALSE, "Utah" = TRUE, "Vermont" = FALSE, "Virginia" = TRUE,
  "West Virginia" = TRUE, "Wyoming" = FALSE
)

# impute only missing values using direct string assignment
clean_data[, metro_yn := ifelse(
  is.na(metro_yn) & state %in% names(impute_as_metro),
  ifelse(impute_as_metro[state], "Metropolitan Statistical Area", "Not Metropolitan Statistical Area"),
  metro_yn
)]

# convert back to factor with consistent levels
clean_data[, metro_yn := factor(
  metro_yn,
  levels = c("Metropolitan Statistical Area", "Not Metropolitan Statistical Area")
)]

# --- drop columns/rows for NA while EXEMPTING the asd_age_col ----------------------------------

# identify and drop columns with >10% missing values (exclude asd_age_col from dropping)
na_proportions <- colMeans(is.na(clean_data))
drop_cols <- setdiff(names(na_proportions[na_proportions > 0.1]), asd_age_col)
cat("Dropping", length(drop_cols), "columns due to >10% missing data\n")
writeLines(drop_cols, "ml-2025/dropped_columns.txt")
clean_data <- clean_data[, !drop_cols, with = FALSE]

# listwise delete remaining NA rows, but ignore asd_age_col when checking completeness
cols_for_cc <- setdiff(names(clean_data), asd_age_col)
clean_data <- clean_data[complete.cases(clean_data[, ..cols_for_cc])]
cat("Dataset now has", nrow(clean_data), "rows after dropping NA rows (ignoring ", asd_age_col, ")\n", sep = "")

# 1) One per line (easy to eyeball)
cat(unique(as.character(var_categories$variable)), sep = "\n")
print()
# -----------------------------------------------------------------------------------------------




# These blocks are for the soaking methods which includes period and then algorithmic fairness variables.

# Ensure source columns are numeric
clean_data$sc_hispanic_copy <- as.numeric(clean_data$sc_hispanic_r)
clean_data$sc_race_copy     <- as.numeric(clean_data$sc_race_r)

# Create race7 composite variable
clean_data <- clean_data %>%
  mutate(
    race7 = case_when(
      sc_hispanic_copy == 1 ~ 1,                                  # Hispanic
      sc_hispanic_copy == 2 & sc_race_copy == 1 ~ 2,              # White non-Hispanic
      sc_hispanic_copy == 2 & sc_race_copy == 2 ~ 3,              # Black non-Hispanic
      sc_hispanic_copy == 2 & sc_race_copy == 4 ~ 4,              # Asian non-Hispanic
      sc_hispanic_copy == 2 & sc_race_copy == 3 ~ 5,              # American Indian or Alaska Native non-Hispanic
      sc_hispanic_copy == 2 & sc_race_copy == 5 ~ 6,              # Native Hawaiian or Pacific Islander non-Hispanic
      sc_hispanic_copy == 2 & sc_race_copy == 6 ~ 7,              # Multi-Race non-Hispanic
      is.na(sc_hispanic_copy) | is.na(sc_race_copy) ~ NA_real_,   # Missing any source var
      TRUE ~ NA_real_
    )
  )

# Drop variables used to create composite
composite_sources <- c("sc_hispanic_copy", "sc_race_copy")
clean_data <- clean_data[, !composite_sources, with = FALSE]

race7_labels <- c(
  "1" = "Hispanic",
  "2" = "White, non-Hispanic",
  "3" = "Black, non-Hispanic",
  "4" = "Asian, non-Hispanic",
  "5" = "American Indian or Alaska Native, non-Hispanic",
  "6" = "Native Hawaiian or Other Pacific Islander, non-Hispanic",
  "7" = "Multi-Race, non-Hispanic"
)
clean_data$race7 <- factor(clean_data$race7, levels = 1:7, labels = race7_labels)

# Create povlev4 from fpl_i1
clean_data <- clean_data %>%
  mutate(povlev4 = case_when(
    fpl_i1 > 0 & fpl_i1 <= 99 ~ 1,
    fpl_i1 >= 100 & fpl_i1 <= 199 ~ 2,
    fpl_i1 >= 200 & fpl_i1 <= 399 ~ 3,
    fpl_i1 >= 400 ~ 4,
    TRUE ~ NA_real_
  ))

povlev4_labels <- c(
  "1" = "0-99% FPL",
  "2" = "100%-199% FPL",
  "3" = "200%-399% FPL",
  "4" = "400% FPL or greater"
)
clean_data$povlev4 <- factor(clean_data$povlev4, levels = 1:4, labels = povlev4_labels)

# copy all other algorithmic fairness so we can one hot encode the rest of it and remove selectively
clean_data$sex_fairness        <- clean_data$sc_sex
clean_data$hhlanguage_fairness <- clean_data$hhlanguage
clean_data$instype_fairness    <- clean_data$instype

# relabel complex things
table(clean_data$instype)
instype_labels <- c(
  "Public only (government assistance)" = "Public only",
  "Private only (privately purchased, including through ACA marketplace, through employer, or TRICARE)" = "Private only",
  "Private and public" = "Both",
  "Not insured" = "Uninsured"
)
clean_data$instype <- factor(clean_data$instype, levels = names(instype_labels), labels = instype_labels)

table(clean_data$sc_race_r)
race_labels <- c(
  "White alone" = "White",
  "Black or African American alone" = "Black",
  "American Indian or Alaska Native alone" = "AI_AN",
  "Asian alone" = "Asian",
  "Native Hawaiian and Other Pacific Islander alone" = "NH_PI",
  "Two or More Races" = "Multi_Race"
)
clean_data$sc_race_r <- factor(clean_data$sc_race_r, levels = names(race_labels), labels = race_labels)

table(clean_data$sc_hispanic_r)
hispanic_labels <- c(
  "Hispanic or Latino Origin" = "Hispanic",
  "Not Hispanic or Latino Origin" = "Non_Hispanic"
)
clean_data$sc_hispanic_r <- factor(clean_data$sc_hispanic_r, levels = names(hispanic_labels), labels = hispanic_labels)

# Create 'period' column based on 'year'
clean_data[, period := fifelse(
  year %in% 2016:2017, 1,
  fifelse(year %in% 2018:2019, 2,
          fifelse(year %in% 2020:2021, 3,
                  fifelse(year %in% 2022:2023, 4, NA_integer_)))
)]

table(clean_data$period)

cat("sc_race_r levels:\n"); print(levels(clean_data$sc_race_r))
cat("Current reference category used in one-hot encoding would be:\n"); print(tail(levels(clean_data$sc_race_r), 1))

# Step 4: One-Hot Encoding for Factor Variables with conditional reference
onehot_data <- copy(clean_data)  # Make a copy of the dataset
category_map <- list()           # Store one-hot encoded variable-category pairs

# Variables to exclude from one-hot encoding
no_onehot_vars <- c("race7", "povlev4", "sex_fairness", "hhlanguage_fairness", "instype_fairness")

# Special case variables where reference-level rule is reversed
reverse_reference_vars <- c(
  "sc_sex",
  "birthwt","k4q22_r","k4q24_r","wgtconc","k4q04_r","k5q20_r","k5q31_r","higrade",
  "k5q11","instype","k8q11","higrade_tvis",
  "arrangehc","athomehc",
  "k4q02_r"
)

for (col in names(onehot_data)) {
  if (is.factor(onehot_data[[col]]) && !(col %in% no_onehot_vars)) {
    levels_vec <- levels(onehot_data[[col]])
    n_levels <- length(levels_vec)
    # Determine which level to drop (reference)
    drop_first <- if (n_levels == 2) (col %in% reverse_reference_vars) else !(col %in% reverse_reference_vars)
    encoded_levels <- if (drop_first) levels_vec[-1] else levels_vec[-length(levels_vec)]
    for (level in encoded_levels) {
      new_col_name <- paste0(col, "=", level)
      onehot_data[[new_col_name]] <- as.integer(onehot_data[[col]] == level)
      category <- var_categories[variable == col, category]
      category_map[[length(category_map) + 1]] <- data.table(column_name = new_col_name, category = category)
    }
    onehot_data[[col]] <- NULL  # Remove original factor column
  } else {
    # add non-factor columns to the map EXCEPT the age column (kept separate)
    if (col != asd_age_col) {
      category <- var_categories[variable == col, category]
      category_map[[length(category_map) + 1]] <- data.table(column_name = col, category = category)
    }
  }
}

# Step 5: Convert the category mapping list into a data.table and save it
category_map_dt <- rbindlist(category_map)

# after building category_map_dt exclude the fairness columns from it
intersect(no_onehot_vars, category_map_dt$column_name)

fwrite(category_map_dt, "ml-2025/2016_2023_SOAK_categories.csv")
cat("Saved new category mapping with", nrow(category_map_dt), "entries\n")

# ---------------- Export ASD diagnosis age as a standalone, row-aligned CSV ----------------
asd_age_dt <- data.table(k2q35a_1_years = onehot_data[[asd_age_col]])
fwrite(asd_age_dt, "ml-2025/asd_diagnosis_age.csv")
# -------------------------------------------------------------------------------------------

# Remove the age column so the main outputs remain unchanged
onehot_data[, (asd_age_col) := NULL]

# Step 6: Save the final cleaned, one-hot encoded dataset
fwrite(onehot_data, "ml-2025/2016_2023_SOAK.csv")
cat("Saved final dataset with", ncol(onehot_data), "columns\n")

# this is where you can check on columns and counts to verify you did this process properly
table(onehot_data$`sc_sex=Female`)
table(clean_data$sc_sex)
