# =============================================================================
# 03_kmeans.R
# Project 3: Customer Segmentation, Retention Modeling, and Marketing Allocation
#
# Covers: Part 4 (k-means), run on BOTH
#   (a) the original standardized behavioral variables, and
#   (b) the first 3 principal component scores
# Compares k = 2 to 6 on:
#   1. elbow method (within-cluster sum of squares)
#   2. average silhouette width
#   3. cluster sizes
#   4. stability across different random starts
#   5. whether the groups are large and actionable enough to use
#
# Needs: 02_pca.R in the same folder (it runs 01_build_customer_data.R itself)
# =============================================================================

source("02_pca.R")     # gives us: pca, pca_input, pca_data, behavior_vars, packages
library(cluster)       # silhouette()

dir.create("figures", showWarnings = FALSE)

# -----------------------------------------------------------------------------
# 0. Settings you can change
# -----------------------------------------------------------------------------
k_values <- 2:6
n_pcs    <- 3          # number of principal components to cluster on
n_runs   <- 20         # random restarts used to test stability

# Rules of thumb for "is this solution usable?" (adjust to your judgment)
min_share_ok <- 0.05   # smallest cluster should hold at least 5% of households
max_share_ok <- 0.60   # largest cluster shouldn't be a 60%+ catch-all
min_sil_ok   <- 0.25   # average silhouette; below ~0.25 means little real structure
min_ari_ok   <- 0.80   # average agreement across random starts (1 = identical)

# -----------------------------------------------------------------------------
# 1. The two data representations
#    Both use the same preprocessing as PCA (log1p if use_log is TRUE, then
#    standardized), so any difference comes only from using PCs vs. all variables.
# -----------------------------------------------------------------------------
pca_label <- paste0("PCA (PC1-PC", n_pcs, ")")

cluster_inputs <- list(
  "Original (scaled)" = scale(pca_input),
  pca$x[, 1:n_pcs]
)
names(cluster_inputs)[2] <- pca_label

# -----------------------------------------------------------------------------
# 2. Helper: adjusted Rand index (ARI)
#    Measures how similar two clusterings are. 1 = identical groupings,
#    around 0 = no better than chance. Cluster NUMBERS don't matter, only
#    which households end up together.
# -----------------------------------------------------------------------------
adj_rand_index <- function(a, b) {
  tab      <- table(a, b)
  n        <- sum(tab)
  sum_comb <- function(x) sum(choose(x, 2))
  sum_ij   <- sum_comb(tab)
  sum_i    <- sum_comb(rowSums(tab))
  sum_j    <- sum_comb(colSums(tab))
  expected <- sum_i * sum_j / choose(n, 2)
  max_idx  <- (sum_i + sum_j) / 2
  (sum_ij - expected) / (max_idx - expected)
}

# -----------------------------------------------------------------------------
# 3. Helper: evaluate one value of k on one data representation
# -----------------------------------------------------------------------------
evaluate_k <- function(x, k, d) {

  # Reference solution: best of 25 random starts
  set.seed(2026 + k)
  ref <- kmeans(x, centers = k, nstart = 25, iter.max = 100)

  # Average silhouette width (how well each household fits its own cluster
  # vs. the nearest other cluster; ranges from -1 to 1, higher is better)
  sil     <- silhouette(ref$cluster, d)
  avg_sil <- mean(sil[, "sil_width"])

  # Stability: re-run k-means many times with a SINGLE random start each,
  # then compare each result to the reference solution
  runs <- map(seq_len(n_runs), function(i) {
    set.seed(1000 * k + i)
    kmeans(x, centers = k, nstart = 1, iter.max = 100)
  })
  ari      <- map_dbl(runs, function(r) adj_rand_index(ref$cluster, r$cluster))
  wss_runs <- map_dbl(runs, "tot.withinss")

  # Cluster sizes, largest to smallest
  sizes_sorted <- sort(ref$size, decreasing = TRUE)
  n_total      <- sum(ref$size)

  # Retention rate by cluster (used only to evaluate, never to build clusters)
  ret_by_cluster <- tapply(pca_data$retained, ref$cluster, mean)

  list(
    clusters = ref$cluster,
    sizes = tibble(
      k            = k,
      cluster_rank = seq_len(k),
      n            = sizes_sorted,
      share        = sizes_sorted / n_total
    ),
    summary = tibble(
      k                 = k,
      tot_withinss      = ref$tot.withinss,
      pct_var_explained = ref$betweenss / ref$totss,
      avg_silhouette    = avg_sil,
      min_n             = min(ref$size),
      min_share         = min(ref$size) / n_total,
      max_share         = max(ref$size) / n_total,
      sizes             = paste(sizes_sorted, collapse = " / "),
      mean_ari          = mean(ari),
      min_ari           = min(ari),
      pct_runs_at_best  = mean(wss_runs <= ref$tot.withinss * 1.001),
      retention_spread  = max(ret_by_cluster) - min(ret_by_cluster)
    )
  )
}

# -----------------------------------------------------------------------------
# 4. Run everything: each representation x each k
# -----------------------------------------------------------------------------
results <- imap(cluster_inputs, function(x, name) {
  d <- dist(x)    # computed once per representation
  res <- map(k_values, function(k) evaluate_k(x, k, d))
  names(res) <- as.character(k_values)
  res
})

diagnostics <- imap(results, function(res, name) {
  bind_rows(map(res, "summary")) |> mutate(representation = name, .before = 1)
}) |> bind_rows()

sizes_all <- imap(results, function(res, name) {
  bind_rows(map(res, "sizes")) |> mutate(representation = name, .before = 1)
}) |> bind_rows()

# -----------------------------------------------------------------------------
# 5. Is each solution large enough, stable enough, and separated enough to use?
#    This is a screen, not a verdict: you still need to profile the clusters
#    (section 8) and ask whether each group would be treated differently.
# -----------------------------------------------------------------------------
diagnostics <- diagnostics |>
  mutate(
    size_ok   = min_share >= min_share_ok & max_share <= max_share_ok,
    sil_ok    = avg_silhouette >= min_sil_ok,
    stable_ok = mean_ari >= min_ari_ok,
    usable    = size_ok & sil_ok & stable_ok
  )

print(diagnostics |> select(-tot_withinss), n = Inf, width = Inf)

# -----------------------------------------------------------------------------
# 6. Plots
# -----------------------------------------------------------------------------

# 6a. Elbow plot: look for where the curve bends and flattens.
#     (Each panel has its own y-axis because the PCA data has less total variance.)
elbow_plot <- ggplot(diagnostics, aes(x = k, y = tot_withinss)) +
  geom_line() +
  geom_point(size = 2) +
  facet_wrap(~ representation, scales = "free_y") +
  labs(title = "Elbow method", x = "Number of clusters (k)",
       y = "Total within-cluster sum of squares") +
  theme_minimal()

# 6b. Average silhouette width: higher is better; dashed line = rule of thumb
silhouette_plot <- ggplot(diagnostics,
                          aes(x = k, y = avg_silhouette, color = representation)) +
  geom_line() +
  geom_point(size = 2) +
  geom_hline(yintercept = min_sil_ok, linetype = "dashed") +
  labs(title = "Average silhouette width", x = "Number of clusters (k)",
       y = "Average silhouette width", color = NULL) +
  theme_minimal()

# 6c. Cluster sizes: each bar is one cluster (largest to smallest).
#     Dashed line = minimum share you'd accept.
size_plot <- ggplot(sizes_all, aes(x = factor(cluster_rank), y = share)) +
  geom_col() +
  geom_hline(yintercept = min_share_ok, linetype = "dashed") +
  facet_grid(representation ~ k, labeller = label_both) +
  scale_y_continuous(labels = scales::percent) +
  labs(title = "Cluster sizes", x = "Cluster (ordered by size)",
       y = "Share of households") +
  theme_minimal()

# 6d. Stability: agreement with the reference solution across random starts
stability_long <- diagnostics |>
  select(representation, k, mean_ari, min_ari) |>
  pivot_longer(c(mean_ari, min_ari), names_to = "measure", values_to = "ari") |>
  mutate(measure = recode(measure, mean_ari = "Average", min_ari = "Worst run"))

stability_plot <- ggplot(stability_long,
                         aes(x = k, y = ari, color = representation,
                             linetype = measure)) +
  geom_line() +
  geom_point(size = 2) +
  geom_hline(yintercept = min_ari_ok, linetype = "dotted") +
  coord_cartesian(ylim = c(0, 1)) +
  labs(title = "Stability across random starts (adjusted Rand index)",
       x = "Number of clusters (k)", y = "Agreement with reference solution",
       color = NULL, linetype = NULL) +
  theme_minimal()

print(elbow_plot)
print(silhouette_plot)
print(size_plot)
print(stability_plot)

ggsave("figures/kmeans_elbow.png",      elbow_plot,      width = 8, height = 4.5)
ggsave("figures/kmeans_silhouette.png", silhouette_plot, width = 7, height = 4.5)
ggsave("figures/kmeans_sizes.png",      size_plot,       width = 10, height = 5)
ggsave("figures/kmeans_stability.png",  stability_plot,  width = 7, height = 4.5)

# -----------------------------------------------------------------------------
# 7. Does clustering on PC1-PC3 change the groups vs. the original variables?
#    ARI near 1 means almost the same households end up together, so keeping
#    only the first PCs barely changes the segmentation.
# -----------------------------------------------------------------------------
agreement <- tibble(k = k_values) |>
  mutate(ari_original_vs_pca = map_dbl(k, function(kk) {
    adj_rand_index(
      results[["Original (scaled)"]][[as.character(kk)]]$clusters,
      results[[pca_label]][[as.character(kk)]]$clusters
    )
  }))

print(agreement)

# -----------------------------------------------------------------------------
# 8. Profile a candidate solution to judge whether it is ACTIONABLE
#    Shows each cluster's size, return rate, and average behavior in the
#    ORIGINAL (untransformed) units so you can describe and name the groups.
#    Ask: are the groups clearly different? Would you treat them differently?
# -----------------------------------------------------------------------------
profile_solution <- function(representation, k) {
  cl <- results[[representation]][[as.character(k)]]$clusters

  pca_data |>
    mutate(cluster = factor(cl)) |>
    group_by(cluster) |>
    summarize(
      n_households  = n(),
      share         = n_households / nrow(pca_data),
      retention_rate = mean(retained),
      across(all_of(behavior_vars), mean),
      .groups = "drop"
    ) |>
    arrange(desc(n_households))
}

# Example: change the representation name and k after reviewing the diagnostics
print(profile_solution("Original (scaled)", 4), width = Inf)
print(profile_solution(pca_label, 4), width = Inf)

# -----------------------------------------------------------------------------
# NEXT: pick your final k and representation, name the segments (Part 5), and
#   keep the cluster labels as a column to use in the retention model (Part 6).
# -----------------------------------------------------------------------------
