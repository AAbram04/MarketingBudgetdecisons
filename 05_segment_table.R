# =============================================================================
# 05_segment_table.R
# Project 3: Customer Segmentation, Retention Modeling, and Marketing Allocation
#
# Covers: Part 5 (segment naming and the segment report table)
# Needs:  02_pca.R in the same folder (it runs 01_build_customer_data.R itself)
# Output: `segment_report` (full table), plus two smaller tables that fit on a
#         page more easily: `report_numbers` and `report_narrative`
#
# The NUMBERS are computed from your data. The TEXT columns are drafted from
# your notes: check every claim against the numbers and edit as needed.
# =============================================================================

source("02_pca.R")

# -----------------------------------------------------------------------------
# 0. Settings (match what you used in 03_kmeans.R and 04_cluster_visualization.R)
# -----------------------------------------------------------------------------
chosen_k      <- 3
use_pca_input <- FALSE
n_pcs         <- 3

# -----------------------------------------------------------------------------
# 1. Re-fit the chosen k-means solution (same seed/settings as the earlier scripts,
#    so the cluster numbers should match your notes)
# -----------------------------------------------------------------------------
z <- scale(pca_input)
x <- if (use_pca_input) pca$x[, 1:n_pcs] else z

set.seed(2026 + chosen_k)
km <- kmeans(x, centers = chosen_k, nstart = 25, iter.max = 100)

# -----------------------------------------------------------------------------
# 2. Computed columns: size, RFM medians, mean PC scores, return rate
#    (RFM values are in original units and cover Jan 1 - Sept 30 only)
# -----------------------------------------------------------------------------
numbers <- pca_data |>
  mutate(cluster = km$cluster) |>
  bind_cols(scores |> select(PC1:PC3)) |>
  group_by(cluster) |>
  summarize(
    n_customers            = n(),
    pct_customers          = round(100 * n_customers / nrow(pca_data), 1),
    median_recency_days    = median(recency),
    median_frequency_trips = median(frequency),
    median_monetary_usd    = round(median(monetary), 2),
    mean_PC1               = round(mean(PC1), 2),
    mean_PC2               = round(mean(PC2), 2),
    mean_PC3               = round(mean(PC3), 2),
    return_rate_pct        = round(100 * mean(retained), 1),
    .groups = "drop"
  ) |>
  mutate(pca_scores = paste0("PC1 = ", mean_PC1,
                             ", PC2 = ", mean_PC2,
                             ", PC3 = ", mean_PC3)) |>
  select(-starts_with("mean_PC"))

print(numbers, width = Inf)

# -----------------------------------------------------------------------------
# 3. Written columns, drafted from your notes
#    IMPORTANT: the cluster numbers below follow YOUR notes (1 = frequent,
#    2 = average, 3 = rare). If kmeans numbered them differently on your
#    machine, check `numbers` above and swap the cluster values here.
#    Text marked "likely" or "probably" is an inference, not something the
#    data proves, so keep that wording.
# -----------------------------------------------------------------------------
segment_text <- tribble(
  ~cluster, ~segment_name, ~evidence, ~needs_behavior, ~marketing_action, ~value_ideas,

  1, "Frequent Variety Shoppers",
  "Shop far more often than the other groups and buy from many more departments. Spend the most overall, even though each trip is only slightly bigger.",
  "Likely want one place for most of their shopping, and value convenience, variety, and being rewarded for loyalty.",
  "Reward loyalty rather than discount: points or tiers based on total spending, early access to new products, and personalized recommendations from departments they use less. Watch for any drop in visits and reach out early.",
  "Raise spending per trip with product bundles, add referral rewards, offer premium or store-brand samples, and use these customers to test new products.",

  2, "Steady Mainstream Shoppers",
  "Sit in the middle on most measures. Shop less often and buy a narrower mix than Cluster 1, but shop more regularly and spend more per trip than Cluster 3.",
  "Probably shop in a steady routine for the basics, and may buy some categories elsewhere.",
  "Encourage more visits and wider variety: deals that combine items from different departments, spend-a-set-amount-and-save offers, and a bonus after a set number of trips.",
  "Because they already shop regularly, small nudges toward more trips or more variety could add real value. Test an offer in one department they rarely buy from and see who responds.",

  3, "Occasional Specific-Item Shoppers",
  "Shop the least often, spend little per trip, and buy a narrow range of products, which suggests they come in for specific items rather than a full shop.",
  "Likely price- or need-driven, coming in for particular items, and may do most of their shopping elsewhere.",
  "Keep it cheap and specific: offers on items they already buy, reminders to restock regular purchases, and a nudge if they have not visited for longer than usual. Avoid costly broad promotions.",
  "Promote the specific items that bring them in, test one coupon in a related department to widen what they buy, and offer a next-visit coupon to bring the next trip sooner."
)

# -----------------------------------------------------------------------------
# 4. Combine into the final report table (the fields Part 5 asks for)
# -----------------------------------------------------------------------------
segment_report <- numbers |>
  left_join(segment_text, by = "cluster") |>
  select(
    cluster,
    segment_name,
    n_customers,
    pct_customers,
    median_recency_days,
    median_frequency_trips,
    median_monetary_usd,
    pca_scores,
    return_rate_pct,
    evidence,
    needs_behavior,
    marketing_action,
    value_ideas
  ) |>
  arrange(cluster)

print(segment_report, width = Inf)

# The full table has 14 columns, which is hard to fit on a page. These two
# smaller tables split it into numbers vs. narrative for easier reading.
report_numbers <- segment_report |>
  select(cluster, segment_name, n_customers, pct_customers,
         median_recency_days, median_frequency_trips, median_monetary_usd,
         return_rate_pct, pca_scores)

report_narrative <- segment_report |>
  select(cluster, segment_name, evidence, needs_behavior,
         marketing_action, value_ideas)

dir.create("figures", showWarnings = FALSE)   # make sure the folder exists

write_csv(segment_report,   "figures/segment_report.csv")
write_csv(report_numbers,   "figures/segment_report_numbers.csv")
write_csv(report_narrative, "figures/segment_report_narrative.csv")

# -----------------------------------------------------------------------------
# 4b. Viewing the tables inside R (you don't need to open the CSV)
# -----------------------------------------------------------------------------
# Option A: spreadsheet-style viewer (opens a new tab in RStudio)
View(report_numbers)
View(report_narrative)

# Option B: one segment at a time, stacked vertically with wrapped text.
#           Easiest way to read the long text columns in the console.
show_segments <- function(df = segment_report, width = 80) {
  for (i in seq_len(nrow(df))) {
    cat("\n", strrep("=", width), "\n", sep = "")
    cat("CLUSTER ", df$cluster[i], ": ", df$segment_name[i], "\n", sep = "")
    cat(strrep("=", width), "\n", sep = "")
    for (col in setdiff(names(df), c("cluster", "segment_name"))) {
      cat("\n", toupper(gsub("_", " ", col)), "\n", sep = "")
      cat(strwrap(as.character(df[[col]][i]), width = width,
                  indent = 2, exdent = 2), sep = "\n")
    }
  }
}
show_segments()

# Option C: scrollable, searchable table (run install.packages("DT") once first)
# DT::datatable(segment_report, options = list(scrollX = TRUE))

# Reference for interpreting the PC scores: which variables define each component
# (loadings) and how much of the variation each component explains
pc_reference <- loadings |>
  select(variable, PC1:PC3) |>
  mutate(across(where(is.numeric), ~ round(.x, 2)))
print(pc_reference)

print(var_table |>
        slice(1:3) |>
        mutate(across(where(is.numeric), ~ round(.x, 3))))

# In your .qmd, formatted versions:
# knitr::kable(report_numbers,   caption = "Segment profile")
# knitr::kable(report_narrative, caption = "Segment interpretation and actions")

# -----------------------------------------------------------------------------
# 5. Key and notes to paste under the table so a reader with no background
#    can follow it
# -----------------------------------------------------------------------------
table_key <- c(
  "Recency: days between a customer's last purchase and Sept 30 (lower = shopped more recently).",
  "Frequency: number of shopping trips from Jan 1 to Sept 30.",
  "Monetary: total dollars spent from Jan 1 to Sept 30.",
  "PC scores: each group's average score on the principal components, which summarize the main ways customers differ (PC1 is the biggest).",
  "Return rate: percent of customers in the group who bought again between Oct 1 and Dec 31.",
  "Note: frequency and product variety differ the most between groups.",
  "Note: PC1 was a relatively strong predictor of whether customers returned (confirm with the Part 6 model)."
)
cat(table_key, sep = "\n")

# -----------------------------------------------------------------------------
# 6. Check your notes against the numbers before finalizing the names
#    - Does Cluster 1 really have the highest frequency and spending?
#      (and what is its return rate? The "reward, don't discount" action
#      assumes it is high.)
#    - Is Cluster 3 really the lowest-frequency, smallest-spend group?
#    - Does the ordering of return_rate_pct match your note about PC1?
#    If a claim doesn't hold, change the name or text to match the data.
# -----------------------------------------------------------------------------
