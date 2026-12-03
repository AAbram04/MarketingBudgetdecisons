# =============================================================================
# 04_cluster_visualization.R
# Project 3: Customer Segmentation, Retention Modeling, and Marketing Allocation
#
# Covers: visualizing the chosen k-means solution (Parts 4-5)
#   - where the clusters sit in PCA space
#   - which variables separate the clusters
# Needs: 02_pca.R (which runs 01_build_customer_data.R) in the same folder
# =============================================================================

source("02_pca.R")   # gives us: pca, pca_input, pca_data, scores, var_table,
                     #           behavior_vars, loadings, and all packages

dir.create("figures", showWarnings = FALSE)

# -----------------------------------------------------------------------------
# 0. Settings
#    use_pca_input = FALSE #-> cluster the original standardized variables
    use_pca_input = TRUE  #-> cluster the first n_pcs principal components
#    Match whichever version you chose in 03_kmeans.R.
# -----------------------------------------------------------------------------
chosen_k      <- 3
use_pca_input <- FALSE
n_pcs         <- 3

# -----------------------------------------------------------------------------
# 1. Fit the chosen k-means solution
#    Uses the same seed and settings as the reference solution in 03_kmeans.R,
#    so the cluster numbers should match what you saw there.
# -----------------------------------------------------------------------------
z <- scale(pca_input)                         # standardized (and logged) variables
x <- if (use_pca_input) pca$x[, 1:n_pcs] else z

set.seed(2026 + chosen_k)
km      <- kmeans(x, centers = chosen_k, nstart = 25, iter.max = 100)
cluster <- factor(km$cluster)

# Data frames used by the plots below
z_df  <- as_tibble(z) |> mutate(cluster = cluster)             # standardized variables
pc_df <- as_tibble(pca$x[, 1:3]) |> mutate(cluster = cluster)  # PC scores
pc_pct <- round(100 * var_table$prop_var, 1)                   # % variance per PC

# -----------------------------------------------------------------------------
# 2. Summary table: size, return rate, and typical behavior (original units)
# -----------------------------------------------------------------------------
cluster_summary <- pca_data |>
  mutate(cluster = cluster) |>
  group_by(cluster) |>
  summarize(
    n_households = n(),
    pct          = n_households / nrow(pca_data),
    return_rate  = mean(retained),
    across(all_of(behavior_vars), median, .names = "median_{.col}"),
    .groups = "drop"
  )

print(cluster_summary, width = Inf)

# Reminder of what the principal components mean (use this to interpret the plots)
print(loadings |> select(variable, PC1:PC3), n = Inf)

# -----------------------------------------------------------------------------
# 3. WHERE the clusters sit: households on the principal components
#    Each dot is a household. Ellipses show where most of each cluster lies.
#    Overlap between ellipses means those clusters are not sharply separated.
# -----------------------------------------------------------------------------
plot_pc_pair <- function(xpc, ypc) {
  ggplot(pc_df, aes(x = .data[[xpc]], y = .data[[ypc]], color = cluster)) +
    geom_point(alpha = 0.5) +
    stat_ellipse(level = 0.9, linewidth = 1) +
    labs(
      title = paste0("Clusters (k = ", chosen_k, ") on ", xpc, " and ", ypc),
      x = paste0(xpc, " (", pc_pct[as.integer(sub("PC", "", xpc))], "%)"),
      y = paste0(ypc, " (", pc_pct[as.integer(sub("PC", "", ypc))], "%)"),
      color = "Cluster"
    ) +
    theme_minimal()
}

p_pc12 <- plot_pc_pair("PC1", "PC2")
p_pc13 <- plot_pc_pair("PC1", "PC3")

print(p_pc12)
print(p_pc13)

# -----------------------------------------------------------------------------
# 4. WHICH VARIABLES drive the groups: PCA biplot with the clusters overlaid
#    Dots are households (colored by cluster); arrows are the original variables.
#    A cluster sitting in the direction an arrow points is high on that variable.
#    Arrows pointing the same way are positively correlated.
# -----------------------------------------------------------------------------
p_biplot <- fviz_pca_biplot(
  pca,
  axes         = c(1, 2),
  geom.ind     = "point",
  col.ind      = cluster,
  palette      = "jco",
  addEllipses  = TRUE,
  label        = "var",
  col.var      = "black",
  repel        = TRUE,
  legend.title = "Cluster"
) +
  labs(title = paste0("PCA biplot with k = ", chosen_k, " clusters"))

print(p_biplot)

# -----------------------------------------------------------------------------
# 5. Cluster profile heatmap: average standardized value of each variable
#    Red = above the overall average, blue = below. Values are in standard
#    deviations (z-scores), so variables are directly comparable.
#    (If use_log is TRUE in 02_pca.R, these are z-scores of the log values.)
# -----------------------------------------------------------------------------
centers_long <- z_df |>
  group_by(cluster) |>
  summarize(across(all_of(behavior_vars), mean), .groups = "drop") |>
  pivot_longer(-cluster, names_to = "variable", values_to = "z_mean") |>
  mutate(variable = factor(variable, levels = rev(behavior_vars)))

p_heatmap <- ggplot(centers_long, aes(x = cluster, y = variable, fill = z_mean)) +
  geom_tile(color = "white") +
  geom_text(aes(label = round(z_mean, 2))) +
  scale_fill_gradient2(low = "#2166ac", mid = "white", high = "#b2182b",
                       midpoint = 0, name = "Mean z-score") +
  labs(title = "Cluster profiles (average standardized values)",
       x = "Cluster", y = NULL) +
  theme_minimal()

print(p_heatmap)

# -----------------------------------------------------------------------------
# 6. Distribution of each variable within each cluster
#    Shows the spread inside clusters, not just the averages. Clear separation
#    between boxes means the variable helps define the segments.
# -----------------------------------------------------------------------------
z_long <- z_df |>
  pivot_longer(all_of(behavior_vars), names_to = "variable", values_to = "z")

p_box <- ggplot(z_long, aes(x = cluster, y = z, fill = cluster)) +
  geom_boxplot(outlier.alpha = 0.2, show.legend = FALSE) +
  geom_hline(yintercept = 0, linetype = "dashed") +
  facet_wrap(~ variable) +
  labs(title = "Distribution of each variable by cluster (standardized)",
       x = "Cluster", y = "Standardized value") +
  theme_minimal()

print(p_box)

# -----------------------------------------------------------------------------
# 7. Which variables separate the clusters MOST?
#    For each variable: the share of its total variation that lies BETWEEN
#    clusters (like an R-squared). Higher = the clusters differ a lot on it.
#    Low = the variable looks similar in every cluster.
# -----------------------------------------------------------------------------
separation <- z_long |>
  group_by(variable) |>
  summarize(
    ss_between    = sum(tapply(z, cluster, function(v) length(v) * mean(v)^2)),
    ss_total      = sum(z^2),
    share_between = ss_between / ss_total,
    .groups = "drop"
  ) |>
  arrange(desc(share_between))

print(separation)

p_separation <- ggplot(separation,
                       aes(x = reorder(variable, share_between), y = share_between)) +
  geom_col() +
  coord_flip() +
  scale_y_continuous(labels = scales::percent) +
  labs(title = "How much each variable differs between clusters",
       x = NULL, y = "Share of variation explained by cluster membership") +
  theme_minimal()

print(p_separation)

# -----------------------------------------------------------------------------
# 8. Save the plots
# -----------------------------------------------------------------------------
ggsave("figures/clusters_pc1_pc2.png",     p_pc12,        width = 7, height = 5)
ggsave("figures/clusters_pc1_pc3.png",     p_pc13,        width = 7, height = 5)
ggsave("figures/clusters_biplot.png",      p_biplot,      width = 7, height = 6)
ggsave("figures/cluster_heatmap.png",      p_heatmap,     width = 6, height = 5)
ggsave("figures/cluster_boxplots.png",     p_box,         width = 9, height = 6)
ggsave("figures/cluster_separation.png",   p_separation,  width = 7, height = 4.5)

# -----------------------------------------------------------------------------
# NEXT: use these plots and cluster_summary to name each segment (Part 5),
#   citing the evidence (which variables are high/low, the PC positions, and
#   the return rate).
# -----------------------------------------------------------------------------
