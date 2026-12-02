# =============================================================================
# 07_budget_inputs.R
# Project 3: Customer Segmentation, Retention Modeling, and Marketing Allocation
#
# Covers: the data columns for the Part 7.3 budget table
#   - Customers per segment
#   - Predicted return rate (average model probability per segment)
#   - Value measure (spending per household)
#   plus a few extras that help you justify the allocation
# Needs:  02_pca.R in the same folder, and figures/logistic_models.rds
#         (created by 06_logistic_regression.R, so run that script first)
# Output: figures/budget_inputs.csv
# =============================================================================

source("02_pca.R")   # gives us: pca_data, pca_input, scores + packages

dir.create("figures", showWarnings = FALSE)

# -----------------------------------------------------------------------------
# 0. Settings (match your earlier scripts)
# -----------------------------------------------------------------------------
chosen_k       <- 3
cluster_on_pcs <- FALSE
n_pcs          <- 3

# Predicted probabilities between these values count as the "uncertain middle",
# where marketing has the most room to change the outcome (a judgment call)
uncertain_low  <- 0.30
uncertain_high <- 0.70

# -----------------------------------------------------------------------------
# 1. Re-create the clusters (same seed and settings as 04, 05, and 06)
# -----------------------------------------------------------------------------
z    <- scale(pca_input)
x_cl <- if (cluster_on_pcs) pca$x[, 1:n_pcs] else z

set.seed(2026 + chosen_k)
km <- kmeans(x_cl, centers = chosen_k, nstart = 25, iter.max = 100)

# -----------------------------------------------------------------------------
# 2. Predicted return probability for every household
#    Uses the BASELINE model from 06 (original variables only, no clusters), so
#    the segment-level predictions don't depend on the clusters themselves.
#    Note: most of these households were in the training data, so the
#    predictions are in-sample and may be slightly optimistic.
# -----------------------------------------------------------------------------
saved        <- readRDS("figures/logistic_models.rds")
baseline_fit <- saved$models[[1]]$fit

pred_all <- bind_cols(
  pca_data |> select(household_id, retained, monetary),
  predict(baseline_fit,
          new_data = pca_data |> select(all_of(saved$predictors)),
          type = "prob")
) |>
  mutate(cluster = km$cluster)

# -----------------------------------------------------------------------------
# 3. One row per segment
#    - predicted_return_rate: average predicted probability (for the table)
#    - observed_return_rate:  what actually happened Oct-Dec (a sanity check)
#    - median_spend:          value measure (total spend Jan 1 - Sept 30)
#    - share_of_total_spend:  how much of all revenue the segment accounts for
#    - pct_uncertain_middle:  share of households with a mid-range probability
# -----------------------------------------------------------------------------
budget_inputs <- pred_all |>
  group_by(cluster) |>
  summarize(
    n_customers           = n(),
    predicted_return_rate = mean(.pred_returned),
    observed_return_rate  = mean(retained),
    pct_uncertain_middle  = mean(.pred_returned >= uncertain_low &
                                   .pred_returned <= uncertain_high),
    median_spend          = median(monetary),
    mean_spend            = mean(monetary),
    total_spend           = sum(monetary),
    .groups = "drop"
  ) |>
  mutate(
    pct_customers        = n_customers / sum(n_customers),
    share_of_total_spend = total_spend / sum(total_spend)
  ) |>
  select(cluster, n_customers, pct_customers, predicted_return_rate,
         observed_return_rate, pct_uncertain_middle, median_spend,
         mean_spend, total_spend, share_of_total_spend) |>
  mutate(across(c(pct_customers, predicted_return_rate, observed_return_rate,
                  pct_uncertain_middle, share_of_total_spend), ~ round(.x, 3)),
         across(c(median_spend, mean_spend, total_spend), ~ round(.x, 2)))

print(budget_inputs, width = Inf)
write_csv(budget_inputs, "figures/budget_inputs.csv")

# -----------------------------------------------------------------------------
# Copy these into the yellow cells of the "7.3 Budget Table" tab:
#   Customers             <- n_customers
#   Predicted return rate <- predicted_return_rate
#   Value measure         <- median_spend (or whichever measure you prefer)
# Check that the cluster numbers match your notes (1 = frequent, 2 = average,
# 3 = rare) before copying; swap rows if kmeans numbered them differently.
# -----------------------------------------------------------------------------
