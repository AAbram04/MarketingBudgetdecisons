# =============================================================================
# 02_pca.R
# Project 3: Customer Segmentation, Retention Modeling, and Marketing Allocation
#
# Covers: Part 3 (PCA)
# Needs:  01_build_customer_data.R in the same folder (builds `customers`)
# Output: variance table, loadings table, PC scores, and four plots
# =============================================================================

# Run the first script so the `customers` table and packages are available.
# (Keep both files in the same project folder.)
source("01_build_customer_data.R")

# -----------------------------------------------------------------------------
# 1. Choose the variables that go into PCA
#    Only the behavioral variables. NOT household_id, NOT retained (the outcome),
#    and NOT the categorical demographics.
# -----------------------------------------------------------------------------
behavior_vars <- c(
  "recency", "frequency", "monetary", "avg_basket",
  "product_diversity", "category_count", "department_count"
)

pca_data <- customers |>
  select(household_id, retained, all_of(behavior_vars)) |>
  drop_na()

# -----------------------------------------------------------------------------
# 2. Optional log transform
#    Spending and counts are usually right-skewed, so a few huge households can
#    dominate the components. log1p() = log(1 + x) handles zeros safely.
#    Set to FALSE to compare PCA with and without the transform.
# -----------------------------------------------------------------------------
use_log <- TRUE

pca_input <- pca_data |> select(all_of(behavior_vars))

if (use_log) {
  pca_input <- pca_input |> mutate(across(everything(), log1p))
}

# -----------------------------------------------------------------------------
# 3. Run PCA
#    center = TRUE and scale. = TRUE standardize every variable (mean 0, sd 1)
#    so no variable dominates just because of its units (dollars vs. counts).
# -----------------------------------------------------------------------------
pca <- prcomp(pca_input, center = TRUE, scale. = TRUE)

summary(pca)

# -----------------------------------------------------------------------------
# 4. Explained variance
#    - eigenvalue:  variance captured by each component
#    - prop_var:    share of total variance
#    - cum_var:     running total (how many PCs do you need to keep?)
#    Rule of thumb: keep components with eigenvalue > 1, or enough to reach
#    roughly 70-80% cumulative variance. Also look for the elbow in the scree plot.
# -----------------------------------------------------------------------------
var_table <- tibble(
  PC         = colnames(pca$rotation),
  eigenvalue = pca$sdev^2,
  prop_var   = eigenvalue / sum(eigenvalue),
  cum_var    = cumsum(prop_var)
)

print(var_table)

# -----------------------------------------------------------------------------
# 5. Loadings: how each original variable contributes to each component
#    This is what you interpret. Large positive or negative values (roughly
#    beyond +/- 0.3 or 0.4) mean that variable drives the component.
#    Note: the sign of a whole component is arbitrary (PC1 could be flipped);
#    what matters is which variables move together vs. in opposite directions.
# -----------------------------------------------------------------------------
loadings <- as_tibble(pca$rotation, rownames = "variable")

print(loadings, n = Inf)

# -----------------------------------------------------------------------------
# 6. Component scores: each household's position on each PC
#    You can use these later for k-means (Part 4) and for plotting.
# -----------------------------------------------------------------------------
scores <- bind_cols(
  pca_data |> select(household_id, retained),
  as_tibble(pca$x)
)

# -----------------------------------------------------------------------------
# 7. Plots
# -----------------------------------------------------------------------------
dir.create("figures", showWarnings = FALSE)

# 7a. Scree plot: % of variance explained by each component
scree_plot <- fviz_eig(pca, addlabels = TRUE, ncp = length(behavior_vars)) +
  labs(title = "Scree plot: variance explained by each principal component")
print(scree_plot)

# 7b. Variable (loadings) plot: arrows show how each variable relates to PC1 and PC2.
#     Arrows pointing the same way are positively correlated; opposite ways are
#     negatively correlated. Longer arrows are better represented by these two PCs.
var_plot <- fviz_pca_var(
  pca,
  col.var = "contrib",
  gradient.cols = c("#9ecae1", "#3182bd", "#08306b"),
  repel = TRUE
) +
  labs(title = "Variable loadings on PC1 and PC2")
print(var_plot)

# 7c. Contribution of each variable to PC1 (and PC2)
contrib_pc1 <- fviz_contrib(pca, choice = "var", axes = 1) +
  labs(title = "Variable contributions to PC1")
contrib_pc2 <- fviz_contrib(pca, choice = "var", axes = 2) +
  labs(title = "Variable contributions to PC2")
print(contrib_pc1)
print(contrib_pc2)

# 7d. Households plotted on PC1 vs. PC2, colored by whether they returned
#     Look for whether returners and non-returners separate along either axis.
score_plot <- scores |>
  mutate(
    outcome = factor(retained, levels = c(0, 1),
                     labels = c("Did not return", "Returned"))
  ) |>
  ggplot(aes(x = PC1, y = PC2, color = outcome)) +
  geom_point(alpha = 0.5) +
  labs(
    title = "Households on the first two principal components",
    x = paste0("PC1 (", round(100 * var_table$prop_var[1], 1), "%)"),
    y = paste0("PC2 (", round(100 * var_table$prop_var[2], 1), "%)"),
    color = NULL
  ) +
  theme_minimal()
print(score_plot)

# Save the main plots to the figures/ folder
ggsave("figures/pca_scree.png",  scree_plot,  width = 7, height = 5)
ggsave("figures/pca_loadings.png", var_plot,  width = 7, height = 5)
ggsave("figures/pca_scores.png", score_plot,  width = 7, height = 5)

# -----------------------------------------------------------------------------
# NEXT: k-means (Part 4) on either the standardized original variables
#   or the first few PC scores, e.g. scores |> select(PC1:PC3)
# -----------------------------------------------------------------------------
