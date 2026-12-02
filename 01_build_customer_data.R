# =============================================================================
# 01_build_customer_data.R
# Project 3: Customer Segmentation, Retention Modeling, and Marketing Allocation
#
# Covers: Part 1 (time windows) and Part 2 (customer-level data set)
# Output: `customers`, one row per household, with features and `retained`
# Data:   completejourney package, using the built-in transactions_sample
# =============================================================================

# -----------------------------------------------------------------------------
# 0. Setup
# -----------------------------------------------------------------------------
# Install once, then leave commented out so it doesn't reinstall every run
# install.packages(c("completejourney", "tidyverse", "tidymodels", "factoextra"))

library(completejourney)
library(tidyverse)
library(tidymodels)
library(factoextra)

data(demographics)
data(transactions_sample)
data(products)

# -----------------------------------------------------------------------------
# 1. Prepare the transactions
#    Each row is one product (line item) in one basket, NOT one shopping trip.
# -----------------------------------------------------------------------------
tx <- transactions_sample |>
  mutate(date = as.Date(transaction_timestamp))

# Check the date range and confirm the year before hardcoding the cutoff below
range(tx$date)

# -----------------------------------------------------------------------------
# 2. Split into feature period (Jan 1 - Sept 30) and holdout period (Oct 1 - Dec 31)
#    Features come ONLY from the feature period. The holdout period is used
#    ONLY to decide who returned. This prevents data leakage.
# -----------------------------------------------------------------------------
cutoff <- as.Date("2017-09-30")   # adjust the year if range(tx$date) says otherwise

feature_tx <- tx |> filter(date <= cutoff)
holdout_tx <- tx |> filter(date >  cutoff)

# -----------------------------------------------------------------------------
# 3. Create the outcome: households that bought anything in the holdout period
# -----------------------------------------------------------------------------
returned <- holdout_tx |>
  distinct(household_id) |>
  mutate(retained = 1)

# -----------------------------------------------------------------------------
# 4. Core RFM features (one row per household, feature period only)
#    - recency:    days between last purchase and the cutoff date
#    - frequency:  number of distinct baskets (shopping trips)
#    - monetary:   total spending
#    - avg_basket: average spending per trip
# -----------------------------------------------------------------------------
rfm <- feature_tx |>
  group_by(household_id) |>
  summarize(
    recency   = as.numeric(cutoff - max(date)),
    frequency = n_distinct(basket_id),
    monetary  = sum(sales_value)
  ) |>
  mutate(avg_basket = monetary / frequency)

# -----------------------------------------------------------------------------
# 5. Product features (feature period only)
#    Join transactions to the products table, then count breadth of purchases.
#    - product_diversity: number of distinct products bought
#    - category_count:    number of distinct product categories bought
#    - department_count:  number of distinct departments bought
#    You can also roll up by manufacturer_id or brand (see products columns).
# -----------------------------------------------------------------------------
product_features <- feature_tx |>
  left_join(products, by = "product_id") |>
  group_by(household_id) |>
  summarize(
    product_diversity = n_distinct(product_id),
    category_count    = n_distinct(product_category),
    department_count  = n_distinct(department)
  )

# -----------------------------------------------------------------------------
# 6. Combine everything into the customer table
#    Demographics exist for only SOME households, so we left join and add a flag.
#    Decide how to handle the missing ones (drop, impute, or an "Unknown" level)
#    and explain that choice in your report.
# -----------------------------------------------------------------------------
customers <- rfm |>
  left_join(product_features, by = "household_id") |>
  left_join(demographics,     by = "household_id") |>
  mutate(has_demographics = !is.na(household_size)) |>
  # Attach the outcome; households not in `returned` get NA, which becomes 0
  left_join(returned, by = "household_id") |>
  mutate(retained = replace_na(retained, 0))

# -----------------------------------------------------------------------------
# 7. Quick sanity checks
# -----------------------------------------------------------------------------
glimpse(customers)
summary(customers)
nrow(customers)                     # number of households
table(customers$retained)           # how many returned vs. did not
mean(customers$retained)            # overall return rate
table(customers$has_demographics)   # how many households have demographics

# -----------------------------------------------------------------------------
# NEXT: PCA (Part 3) on the standardized behavioral columns, e.g.
#   recency, frequency, monetary, avg_basket, product_diversity,
#   category_count, department_count
# -----------------------------------------------------------------------------
