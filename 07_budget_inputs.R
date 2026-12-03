# =============================================================================
# 07_budget_inputs.R
# Project 3: Customer Segmentation, Retention Modeling, and Marketing Allocation
#
# Covers:
#   - Part 6.2 follow-up: model performance within each segment (test set)
#   - Part 7.2: strategic framework table
#   - Part 7.3: complete $1,000,000 marketing budget allocation table,
#               per-customer spend calculations, and summary plots
# Needs:  02_pca.R in the same folder, and figures/logistic_models.rds
#         (created by 06_logistic_regression.R, so run that script first)
# Output: figures/budget_inputs.csv, figures/budget_strategy_7_2.csv,
#         figures/budget_table_7_3.csv (plus numbers/narrative splits),
#         figures/logit_metrics_by_cluster.csv, and two plots in figures/
# =============================================================================

source("02_pca.R")   # gives us: pca_data, pca_input, scores + packages

dir.create("figures", showWarnings = FALSE)

# -----------------------------------------------------------------------------
# 0. Settings (match your earlier scripts)
# -----------------------------------------------------------------------------
chosen_k       <- 3
cluster_on_pcs <- FALSE
n_pcs          <- 3
total_budget   <- 1000000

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

cluster_lookup <- pca_data |>
  select(household_id) |>
  mutate(cluster = km$cluster)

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
# 3. Raw segment inputs (one row per segment)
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
# 4. Part 6.2 check: How well does the baseline model perform WITHIN each cluster?
#    Evaluated strictly on the held-out test set from 06_logistic_regression.R.
# -----------------------------------------------------------------------------
test_with_cluster <- testing(saved$split) |>
  left_join(cluster_lookup, by = "household_id")

test_scored <- bind_cols(
  test_with_cluster |> select(household_id, cluster, retained),
  predict(baseline_fit,
          new_data = test_with_cluster |> select(all_of(saved$predictors)),
          type = "prob")
) |>
  mutate(.pred_class = factor(
    if_else(.pred_returned >= saved$cutoff, "returned", "not_returned"),
    levels = levels(retained)
  ))

metrics_by_cluster <- test_scored |>
  group_by(cluster) |>
  summarize(
    n_test          = n(),
    observed_return = mean(retained == "returned"),
    mean_pred_prob  = mean(.pred_returned),
    roc_auc         = if (n_distinct(retained) == 2) {
      roc_auc_vec(retained, .pred_returned)
    } else NA_real_,
    accuracy        = accuracy_vec(retained, .pred_class),
    sensitivity     = sens_vec(retained, .pred_class),
    specificity     = spec_vec(retained, .pred_class),
    .groups = "drop"
  ) |>
  mutate(across(where(is.numeric) & !matches("cluster|n_test"), ~ round(.x, 3)))

cat("\nBaseline model performance by cluster (held-out test set, cutoff =",
    saved$cutoff, "):\n")
print(metrics_by_cluster, width = Inf)
write_csv(metrics_by_cluster, "figures/logit_metrics_by_cluster.csv")

# -----------------------------------------------------------------------------
# 5. Part 7.2: Strategic framework & budget plan (from your notes)
#    IMPORTANT: Check `budget_inputs` above to confirm that:
#      1 = Frequent Variety Shoppers (highest spend & return rate)
#      2 = Steady Mainstream Shoppers (middle)
#      3 = Occasional Specific-Item Shoppers (lowest spend & return rate)
#    If kmeans numbered them differently on your machine, swap the cluster IDs.
# -----------------------------------------------------------------------------
budget_plan <- tribble(
  ~cluster, ~segment_name, ~tier, ~allocation, ~strategic_goal, ~budget_logic, ~marketing_action, ~justification, ~success_metric,
  
  1,
  "Cluster 1: Frequent Variety Shoppers",
  "Protect (high-value, loyal)",
  300000,
  "Protect and keep them. They already shop often, and recency and frequency were the strongest predictors of returning in the model.",
  "Moderate, efficient investment. Fund a frequency rewards program (e.g., a reward for 5 purchases in a month) and reach out when a customer's visit frequency dips. Avoid broad discounts, since these customers already return.",
  "Frequency rewards program (e.g., reward for 5 trips/month), early access to new products, and automated outreach when visit frequency dips; avoid broad discounting.",
  "Fund retention and early-warning outreach for the group with the highest odds of returning. The goal is protecting existing loyalty without subsidizing purchases they would make anyway.",
  "Retention rate, average monthly trip frequency, and recovery rate after a frequency-dip alert.",
  
  2,
  "Cluster 2: Steady Mainstream Shoppers",
  "Grow (middle, highest upside)",
  600000,
  "Grow them: encourage more frequent visits and wider variety to move them toward Cluster 1 behavior.",
  "Largest allocation. They are the most inconsistent group, so extra spending is most likely to change what they do. Fund the rewards program, variety advertising, and cross-department discounts that help move customers up to Cluster 1.",
  "Frequency rewards program, advertising of product variety, and cross-promotion discounts in departments they do not currently buy from.",
  "Largest share (60%) because they sit in the uncertain middle with roughly one-third of Cluster 1's odds of returning, giving marketing the most room to tip behavior. Targets recency and frequency, the strongest model predictors.",
  "Incremental visit frequency, new departments shopped per household, and share of customers migrating into Cluster 1 behavior.",
  
  3,
  "Cluster 3: Occasional Specific-Item Shoppers",
  "Low-touch (control costs)",
  100000,
  "Control costs: build awareness and encourage some extra spending without heavy investment.",
  "Smallest allocation. Use low-cost, mostly automated communication, such as awareness messages and offers on items they already buy. Lowest odds of returning, so avoid expensive outreach.",
  "Low-cost automated awareness messages, restock reminders, and targeted offers on specific items they already buy.",
  "Smallest share (10%) because they have the lowest odds of returning (under one-third of Cluster 1's) and lowest historical spend; keeps inexpensive contact active rather than dropping to zero.",
  "Incremental repeat-trip rate and return on ad spend (ROAS) relative to low campaign cost."
)

# Verify allocations sum to the $1,000,000 budget
stopifnot(sum(budget_plan$allocation) == total_budget)

# Save the Part 7.2 Strategic Framework table
budget_strategy_7_2 <- budget_plan |>
  select(
    `Segment type`        = segment_name,
    Tier                  = tier,
    `Strategic goal`      = strategic_goal,
    `Possible budget logic` = budget_logic
  )

write_csv(budget_strategy_7_2, "figures/budget_strategy_7_2.csv")

# -----------------------------------------------------------------------------
# 6. Part 7.3: Required Budget Allocation Table (with Total row)
# -----------------------------------------------------------------------------
budget_combined <- budget_inputs |>
  left_join(budget_plan, by = "cluster") |>
  arrange(cluster) |>
  mutate(
    pct_budget       = allocation / total_budget,
    spend_per_cust   = allocation / n_customers
  )

# Numeric-formatted rows for the required 7.3 table
segment_rows <- budget_combined |>
  transmute(
    Segment                 = segment_name,
    Customers               = n_customers,
    `Predicted return rate` = scales::percent(predicted_return_rate, accuracy = 0.1),
    `Value measure (median spend)` = scales::dollar(median_spend, accuracy = 0.01),
    `Marketing action`      = marketing_action,
    Allocation              = scales::dollar(allocation, accuracy = 1),
    `Percent of budget`     = scales::percent(pct_budget, accuracy = 1),
    `Budget per customer`   = scales::dollar(spend_per_cust, accuracy = 0.01),
    Justification           = justification
  )

total_row <- tibble(
  Segment                 = "Total",
  Customers               = sum(budget_combined$n_customers),
  `Predicted return rate` = scales::percent(mean(pred_all$.pred_returned), accuracy = 0.1),
  `Value measure (median spend)` = scales::dollar(median(pred_all$monetary), accuracy = 0.01),
  `Marketing action`      = "",
  Allocation              = scales::dollar(sum(budget_combined$allocation), accuracy = 1),
  `Percent of budget`     = "100%",
  `Budget per customer`   = scales::dollar(total_budget / nrow(pred_all), accuracy = 0.01),
  Justification           = ""
)

budget_table_7_3 <- bind_rows(segment_rows, total_row)

# Split into compact numbers vs. narrative tables so they fit cleanly in Quarto
budget_table_numbers <- budget_table_7_3 |>
  select(Segment, Customers, `Predicted return rate`,
         `Value measure (median spend)`, Allocation,
         `Percent of budget`, `Budget per customer`)

budget_table_narrative <- budget_combined |>
  transmute(
    Segment            = segment_name,
    Allocation         = scales::dollar(allocation, accuracy = 1),
    `Marketing action` = marketing_action,
    Justification      = justification,
    `Success metric`   = success_metric
  )

print(budget_table_numbers, width = Inf)
write_csv(budget_table_7_3,       "figures/budget_table_7_3.csv")
write_csv(budget_table_numbers,   "figures/budget_table_numbers.csv")
write_csv(budget_table_narrative, "figures/budget_table_narrative.csv")

# -----------------------------------------------------------------------------
# 7. Plots for Part 7 (saved to figures/ for your Quarto report)
# -----------------------------------------------------------------------------

# 7a. Share of customers vs. share of historical spend vs. share of budget
share_long <- budget_combined |>
  select(segment_name, pct_customers, share_of_total_spend, pct_budget) |>
  pivot_longer(-segment_name, names_to = "metric", values_to = "share") |>
  mutate(
    metric = recode(
      metric,
      pct_customers        = "Share of customers",
      share_of_total_spend = "Share of historical spend",
      pct_budget           = "Share of marketing budget"
    ),
    metric = factor(metric, levels = c(
      "Share of customers",
      "Share of historical spend",
      "Share of marketing budget"
    ))
  )

p_budget_shares <- ggplot(share_long, aes(x = segment_name, y = share, fill = metric)) +
  geom_col(position = position_dodge(width = 0.75), width = 0.65) +
  geom_text(
    aes(label = scales::percent(share, accuracy = 1)),
    position = position_dodge(width = 0.75),
    vjust = -0.4, size = 3.2
  ) +
  scale_y_continuous(labels = scales::percent, limits = c(0, 0.85)) +
  labs(
    title = "Budget allocation vs. segment size and historical revenue",
    x = NULL, y = "Share of total", fill = NULL
  ) +
  theme_minimal() +
  theme(
    legend.position = "bottom",
    axis.text.x = element_text(angle = 12, hjust = 1)
  )

# 7b. Predicted return probability distribution by cluster
#     Shaded band highlights the "uncertain middle" where marketing has the
#     most room to influence return behavior.
p_prob_by_cluster <- pred_all |>
  left_join(budget_plan |> select(cluster, segment_name), by = "cluster") |>
  ggplot(aes(x = .pred_returned, fill = segment_name)) +
  annotate("rect", xmin = uncertain_low, xmax = uncertain_high,
           ymin = -Inf, ymax = Inf, alpha = 0.12, fill = "grey40") +
  geom_histogram(bins = 25, alpha = 0.75, show.legend = FALSE) +
  geom_vline(xintercept = saved$cutoff, linetype = "dashed") +
  facet_wrap(~ segment_name, ncol = 1, scales = "free_y") +
  labs(
    title = "Predicted return probability by segment",
    subtitle = paste0("Shaded region = uncertain middle (",
                      scales::percent(uncertain_low), " to ",
                      scales::percent(uncertain_high),
                      "); dashed line = cutoff (", saved$cutoff, ")"),
    x = "Predicted probability of returning",
    y = "Households"
  ) +
  theme_minimal()

print(p_budget_shares)
print(p_prob_by_cluster)

ggsave("figures/budget_allocation_comparison.png", p_budget_shares,   width = 8.5, height = 5)
ggsave("figures/budget_probs_by_cluster.png",      p_prob_by_cluster, width = 7.5, height = 6.5)

# -----------------------------------------------------------------------------
# 8. Console helper: review all Part 7.3 answers & incrementality test plan
# -----------------------------------------------------------------------------
cat("\n=== PART 7.3 EXPERIMENT / INCREMENTALITY NOTE ===\n")
cat(paste(
  "To test whether marketing spend caused additional purchases (rather than",
  "rewarding customers who would have returned anyway), run a randomized",
  "holdout experiment within each segment (e.g., 80% treatment / 20% control",
  "receiving no campaign). Compare incremental return rate, trip frequency,",
  "and net spend (after campaign & discount costs) between treatment and",
  "control within each cluster.\n"
))