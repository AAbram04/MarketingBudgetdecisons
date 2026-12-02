# =============================================================================
# 06_logistic_regression.R
# Project 3: Customer Segmentation, Retention Modeling, and Marketing Allocation
#
# Covers: Part 6.1, 6.2 and 6.3
#   PART A: baseline logistic regression using ONLY the original behavioral
#           variables from the feature period. No clusters, no PCA scores.
#   PART B: compares that baseline with models that use PCA scores and/or the
#           k-means clusters, to see whether they improve the prediction.
# Needs:  02_pca.R in the same folder (it runs 01_build_customer_data.R itself)
# Output: plots and tables are saved in figures/ (tables as figures/logit_*.csv)
# =============================================================================

source("02_pca.R")   # gives us: customers, pca, scores, pca_input, pca_data + packages

dir.create("figures", showWarnings = FALSE)

# Helper: save a table as figures/logit_<name>.csv (and return it unchanged)
save_table <- function(df, name) {
  write_csv(as_tibble(df), file.path("figures", paste0("logit_", name, ".csv")))
  invisible(df)
}

# -----------------------------------------------------------------------------
# 0. Settings: each one is a decision (see the explanation in chat)
# -----------------------------------------------------------------------------
set.seed(2026)                 # makes the split and folds reproducible
train_prop    <- 0.75          # share of households used for training
cv_folds      <- 5             # cross-validation folds on the training data
vif_threshold <- 5             # drop predictors with VIF above this (see section 3)
cutoff        <- 0.4           # TENTATIVE cutoff for calling someone "returned" (compare with the cutoff table)
n_bins        <- 10            # bins for the calibration plot

candidate_predictors <- c(
  "recency", "frequency", "monetary", "avg_basket",
  "product_diversity", "category_count", "department_count"
)

# Set this to a vector of names to skip the automatic VIF screening, e.g.
# manual_predictors <- c("recency", "frequency", "monetary", "department_count")
manual_predictors <- NULL

# -----------------------------------------------------------------------------
# 1. Model data
#    - household_id is NOT a predictor, so it is left out of the modeling frames
#    - retained is a factor whose FIRST level is the event we predict ("returned"),
#      because tidymodels treats the first level as the positive class
# -----------------------------------------------------------------------------
model_data <- customers |>
  select(household_id, retained, all_of(candidate_predictors)) |>
  drop_na() |>
  mutate(retained = factor(retained, levels = c(1, 0),
                           labels = c("returned", "not_returned")))

# Class balance: accuracy is only meaningful relative to this baseline
balance <- model_data |> count(retained) |> mutate(share = n / sum(n))
print(balance)
save_table(balance, "class_balance")
cat("\nAccuracy of always guessing the majority class:",
    round(max(balance$share), 3), "\n")

# -----------------------------------------------------------------------------
# 2. Train/test split (stratified so both sets keep the same return rate)
# -----------------------------------------------------------------------------
split <- initial_split(model_data, prop = train_prop, strata = retained)
train <- training(split)
test  <- testing(split)

cat("\nTraining households:", nrow(train), "| Test households:", nrow(test), "\n")

# -----------------------------------------------------------------------------
# 3. Multicollinearity among predictors (checked on the TRAINING data only)
#    VIF = 1 / (1 - R^2) from regressing each predictor on all the others.
#    About 1 = no overlap; above 5 (or 10) = heavy overlap with other predictors.
#    avg_basket is built from monetary / frequency, and the three breadth
#    variables overlap strongly, so expect some high values here.
#    VIF is computed on log1p() values, matching what the model will use.
# -----------------------------------------------------------------------------
logged_x <- function(vars) {
  train |> select(all_of(vars)) |> mutate(across(everything(), log1p))
}

vif_table <- function(df) {
  tibble(variable = names(df)) |>
    mutate(vif = map_dbl(variable, function(v) {
      f  <- reformulate(setdiff(names(df), v), response = v)
      r2 <- summary(lm(f, data = df))$r.squared
      1 / (1 - r2)
    })) |>
    arrange(desc(vif))
}

cat("\nVIF with all candidate predictors:\n")
vif_all_candidates <- vif_table(logged_x(candidate_predictors))
print(vif_all_candidates)
save_table(vif_all_candidates, "vif_all_candidates")

if (!is.null(manual_predictors)) {
  predictors <- manual_predictors
} else {
  # Drop the worst offender one at a time until every VIF is under the threshold
  predictors <- candidate_predictors
  repeat {
    v <- vif_table(logged_x(predictors))
    if (max(v$vif) <= vif_threshold || length(predictors) <= 2) break
    message("Dropping '", v$variable[1], "' (VIF = ", round(v$vif[1], 1), ")")
    predictors <- setdiff(predictors, v$variable[1])
  }
}

cat("\nPredictors used in the model:", paste(predictors, collapse = ", "), "\n")
cat("\nVIF of the final predictors:\n")
vif_final <- vif_table(logged_x(predictors))
print(vif_final)
save_table(vif_final, "vif_final_predictors")

# Modeling frames contain only the outcome and the chosen predictors
train_m <- train |> select(retained, all_of(predictors))
test_m  <- test  |> select(retained, all_of(predictors))

# -----------------------------------------------------------------------------
# 4. Model specification
#    - log1p transform: the variables are right-skewed (a few huge spenders)
#    - normalize: puts predictors on the same scale, so each coefficient is
#      "per 1 standard deviation" and sizes can be compared
#    - logistic_reg(): models log-odds (of the second level), so predictions are
#      probabilities between 0 and 1
# -----------------------------------------------------------------------------
rec <- recipe(retained ~ ., data = train_m) |>
  step_log(all_numeric_predictors(), offset = 1) |>
  step_normalize(all_numeric_predictors())

log_spec <- logistic_reg() |> set_engine("glm")

wf <- workflow() |>
  add_recipe(rec) |>
  add_model(log_spec)

# -----------------------------------------------------------------------------
# 5. Cross-validation on the training data
#    Gives a more stable performance estimate than one split, and gives
#    out-of-fold predictions we can use to choose a cutoff WITHOUT touching
#    the test set.
# -----------------------------------------------------------------------------
folds <- vfold_cv(train_m, v = cv_folds, strata = retained)

cv_res <- fit_resamples(
  wf,
  resamples = folds,
  metrics   = metric_set(roc_auc, accuracy),
  control   = control_resamples(save_pred = TRUE)
)

cat("\nCross-validated performance (training data):\n")
cv_metrics <- collect_metrics(cv_res)
print(cv_metrics)
save_table(cv_metrics, "cv_metrics")

# -----------------------------------------------------------------------------
# 6. Choosing the probability cutoff
#    Metrics at many cutoffs, from the out-of-fold predictions.
#    Youden's J = sensitivity + specificity - 1 is one data-driven suggestion,
#    but the right cutoff depends on which mistake costs more (see chat).
# -----------------------------------------------------------------------------
oof <- collect_predictions(cv_res)

cutoff_table <- tibble(cutoff = seq(0.1, 0.9, by = 0.05)) |>
  mutate(metrics = map(cutoff, function(cu) {
    est <- factor(if_else(oof$.pred_returned >= cu, "returned", "not_returned"),
                  levels = levels(oof$retained))
    tibble(
      sensitivity = sens_vec(oof$retained, est),
      specificity = spec_vec(oof$retained, est),
      precision   = precision_vec(oof$retained, est),
      accuracy    = accuracy_vec(oof$retained, est)
    )
  })) |>
  unnest(metrics) |>
  mutate(youden_j = sensitivity + specificity - 1)

cat("\nMetrics at different cutoffs (out-of-fold predictions):\n")
print(cutoff_table, n = Inf)
save_table(cutoff_table, "cutoff_table")

cat("\nCutoff with the highest Youden's J:\n")
best_cutoff <- cutoff_table |> slice_max(youden_j, n = 1)
print(best_cutoff)
save_table(best_cutoff, "cutoff_best_youden")

cutoff_plot <- cutoff_table |>
  select(cutoff, sensitivity, specificity, precision) |>
  pivot_longer(-cutoff, names_to = "metric", values_to = "value") |>
  ggplot(aes(x = cutoff, y = value, color = metric)) +
  geom_line() +
  geom_point() +
  geom_vline(xintercept = cutoff, linetype = "dashed") +
  labs(title = "Trade-offs at different probability cutoffs",
       x = "Cutoff", y = "Value", color = NULL) +
  theme_minimal()
print(cutoff_plot)

# -----------------------------------------------------------------------------
# 7. Fit on all training data and evaluate ONCE on the test set
# -----------------------------------------------------------------------------
fit <- fit(wf, data = train_m)

test_preds <- bind_cols(
  test_m |> select(retained),
  predict(fit, test_m, type = "prob")
) |>
  mutate(.pred_class = factor(
    if_else(.pred_returned >= cutoff, "returned", "not_returned"),
    levels = levels(retained)
  ))

# Confusion matrix at the chosen cutoff
cm <- conf_mat(test_preds, truth = retained, estimate = .pred_class)
cat("\nConfusion matrix on the test set (cutoff =", cutoff, "):\n")
print(cm)
save_table(as_tibble(cm$table), "confusion_matrix")

# Confusion matrix as a plot: rows = what the model predicted, columns = what
# actually happened. The diagonal cells are the correct predictions.
cm_plot <- autoplot(cm, type = "heatmap") +
  labs(title = paste0("Confusion matrix (test set, cutoff = ", cutoff, ")"))
print(cm_plot)
ggsave("figures/logit_confusion_matrix.png", cm_plot, width = 5.5, height = 5)

# Accuracy, sensitivity, specificity, precision, F1 at the chosen cutoff
class_metrics <- metric_set(accuracy, sens, spec, precision, f_meas)
cat("\nClassification metrics on the test set:\n")
test_metrics_tbl <- class_metrics(test_preds, truth = retained, estimate = .pred_class)
print(test_metrics_tbl)
save_table(test_metrics_tbl, "test_metrics")

# Accuracy as a percent, next to the "always guess the majority class" baseline
test_accuracy <- accuracy_vec(test_preds$retained, test_preds$.pred_class)
test_majority <- max(mean(test_preds$retained == "returned"),
                     mean(test_preds$retained == "not_returned"))
cat("\nTest-set accuracy (cutoff =", cutoff, "):",
    scales::percent(test_accuracy, accuracy = 0.1), "\n")
cat("Accuracy from always guessing the majority class:",
    scales::percent(test_majority, accuracy = 0.1), "\n")

# ROC-AUC (does not depend on the cutoff)
test_auc <- roc_auc(test_preds, truth = retained, .pred_returned)
cat("\nROC-AUC on the test set:\n")
print(test_auc)
save_table(tibble(cutoff = cutoff,
                  accuracy_pct = round(100 * test_accuracy, 1),
                  majority_guess_pct = round(100 * test_majority, 1),
                  roc_auc = test_auc$.estimate),
           "test_summary")

# -----------------------------------------------------------------------------
# 8. Plots: ROC curve, probability distributions, calibration
# -----------------------------------------------------------------------------
roc_plot <- roc_curve(test_preds, truth = retained, .pred_returned) |>
  autoplot() +
  labs(title = paste0("ROC curve (test set, AUC = ", round(test_auc$.estimate, 3), ")"))

# How separated are the predicted probabilities for returners vs. non-returners?
prob_plot <- ggplot(test_preds, aes(x = .pred_returned, fill = retained)) +
  geom_histogram(bins = 25, alpha = 0.6, position = "identity") +
  geom_vline(xintercept = cutoff, linetype = "dashed") +
  labs(title = "Predicted probability of returning, by actual outcome",
       x = "Predicted probability", y = "Households", fill = "Actual") +
  theme_minimal()

# Calibration: when the model says "70%", do about 70% actually return?
calibration <- test_preds |>
  mutate(bin = ntile(.pred_returned, n_bins)) |>
  group_by(bin) |>
  summarize(
    mean_predicted = mean(.pred_returned),
    observed_rate  = mean(retained == "returned"),
    n              = n(),
    .groups = "drop"
  )

print(calibration)
save_table(calibration, "calibration")

calibration_plot <- ggplot(calibration, aes(x = mean_predicted, y = observed_rate)) +
  geom_abline(linetype = "dashed") +
  geom_line() +
  geom_point(aes(size = n)) +
  coord_equal(xlim = c(0, 1), ylim = c(0, 1)) +
  labs(title = "Calibration plot (points near the dashed line = well calibrated)",
       x = "Average predicted probability", y = "Observed return rate",
       size = "Households") +
  theme_minimal()

print(roc_plot)
print(prob_plot)
print(calibration_plot)

ggsave("figures/logit_cutoffs.png",     cutoff_plot,      width = 7, height = 4.5)
ggsave("figures/logit_roc.png",         roc_plot,         width = 5.5, height = 5)
ggsave("figures/logit_probs.png",       prob_plot,        width = 7, height = 4.5)
ggsave("figures/logit_calibration.png", calibration_plot, width = 5.5, height = 5.5)

# -----------------------------------------------------------------------------
# 9. What the model says: odds ratios of RETURNING
#    IMPORTANT: glm models the SECOND factor level, which here is "not_returned".
#    So the raw coefficients from tidy() describe the odds of NOT returning
#    (the predicted probabilities from predict() are still correct).
#    or_returning() inverts them (1 / ratio, with the interval flipped) so that:
#      above 1 = higher odds of RETURNING; below 1 = lower odds of returning.
#    Predictors are standardized (on the log1p scale), so each ratio is the
#    change in the odds for a 1-standard-deviation increase.
#    Associations only, not proof that changing a variable causes returning.
#    Wide intervals or odd signs can be a sign of the multicollinearity above.
#    The "(Intercept)" row is the baseline odds of returning (all predictors at
#    their average; for models with clusters, also the reference cluster).
# -----------------------------------------------------------------------------
or_returning <- function(fit_obj) {
  extract_fit_parsnip(fit_obj) |>
    tidy(exponentiate = TRUE, conf.int = TRUE) |>
    transmute(
      term,
      odds_ratio_return = 1 / estimate,
      ci_low            = 1 / conf.high,
      ci_high           = 1 / conf.low,
      p.value
    )
}

cat("\nOdds ratios of RETURNING (baseline model):\n")
or_baseline <- or_returning(fit)
print(or_baseline, width = Inf)
save_table(or_baseline, "odds_ratios_baseline")

# =============================================================================
# PART B (6.3): Do PCA scores or clusters improve the prediction?
# =============================================================================
# Design decisions:
#  - Every model uses the SAME train/test split as the baseline, so differences
#    come from the predictors and not from luck in the split.
#  - PCA and k-means were fit on all households, but they never used `retained`,
#    so the outcome does not leak in. (A stricter version would fit them on the
#    training households only and project the test households onto them.)
#  - PC scores are exact combinations of the original variables, so putting them
#    in the SAME model as those variables is redundant by construction
#    (section B4 shows this). Instead we compare ALTERNATIVE sets of predictors.
# =============================================================================

# -----------------------------------------------------------------------------
# B0. Settings
# -----------------------------------------------------------------------------
n_pcs          <- 3        # how many principal components to use
chosen_k       <- 3        # number of clusters (match 04 and 05)
cluster_on_pcs <- FALSE    # FALSE = cluster the original scaled variables, as in 04/05
pc_names       <- paste0("PC", 1:n_pcs)

# -----------------------------------------------------------------------------
# B1. Cluster labels and PC scores for every household
#     (same k-means settings and seed as the earlier scripts)
# -----------------------------------------------------------------------------
z    <- scale(pca_input)
x_cl <- if (cluster_on_pcs) pca$x[, 1:n_pcs] else z

set.seed(2026 + chosen_k)
km <- kmeans(x_cl, centers = chosen_k, nstart = 25, iter.max = 100)

extra_vars <- scores |>
  select(household_id, all_of(pc_names)) |>
  mutate(cluster = factor(km$cluster, levels = 1:chosen_k,
                          labels = paste0("cluster_", 1:chosen_k)))

# Same households, same split as the baseline; just add the new columns
train2 <- train |> left_join(extra_vars, by = "household_id")
test2  <- test  |> left_join(extra_vars, by = "household_id")

cat("\nCluster sizes and return rates in the training data:\n")
cluster_sizes_train <- train2 |>
  group_by(cluster) |>
  summarize(n = n(), return_rate = mean(retained == "returned"),
            .groups = "drop")
print(cluster_sizes_train)
save_table(cluster_sizes_train, "cluster_sizes_train")

# -----------------------------------------------------------------------------
# B2. Fit and evaluate one model for a given set of predictors
#     - original variables: log1p + normalize (as in the baseline)
#     - PC scores: normalize only (they can be negative, so no log)
#     - cluster: turned into dummy (0/1) columns
#     Each model gets cross-validated AUC (training data) and test-set results.
# -----------------------------------------------------------------------------
fit_model <- function(name, log_vars = character(), pc_vars = character(),
                      use_cluster = FALSE) {

  cols <- c(log_vars, pc_vars, if (use_cluster) "cluster")
  tr <- train2 |> select(retained, all_of(cols))
  te <- test2  |> select(retained, all_of(cols))

  rec <- recipe(retained ~ ., data = tr)
  if (length(log_vars) > 0) rec <- rec |> step_log(all_of(log_vars), offset = 1)
  if (length(log_vars) + length(pc_vars) > 0) {
    rec <- rec |> step_normalize(all_numeric_predictors())
  }
  if (use_cluster) rec <- rec |> step_dummy(all_nominal_predictors())

  wf_m <- workflow() |> add_recipe(rec) |> add_model(log_spec)

  # Same seed and outcome means the same fold assignments for every model
  set.seed(2026)
  folds_m <- vfold_cv(tr, v = cv_folds, strata = retained)
  cv      <- fit_resamples(wf_m, resamples = folds_m, metrics = metric_set(roc_auc))
  cv_auc  <- collect_metrics(cv)$mean[1]

  fit_m <- fit(wf_m, data = tr)

  preds <- bind_cols(te |> select(retained),
                     predict(fit_m, te, type = "prob")) |>
    mutate(.pred_class = factor(
      if_else(.pred_returned >= cutoff, "returned", "not_returned"),
      levels = levels(retained)
    ))

  list(name = name, fit = fit_m, preds = preds, cv_auc = cv_auc, train = tr)
}

models <- list(
  fit_model("1. Original variables (baseline)", log_vars = predictors),
  fit_model("2. PCA scores only",               pc_vars = pc_names),
  fit_model("3. Clusters only",                 use_cluster = TRUE),
  fit_model("4. Original variables + clusters", log_vars = predictors, use_cluster = TRUE),
  fit_model("5. PCA scores + clusters",         pc_vars = pc_names,    use_cluster = TRUE)
)
names(models) <- map_chr(models, "name")

# -----------------------------------------------------------------------------
# B3. Compare the models (all use the same cutoff and the same test households)
#     Differences in test AUC of a point or two can be noise, especially with a
#     small test set. Look at cv_auc, AIC (lower is better), and the likelihood
#     ratio tests in B5 as well.
# -----------------------------------------------------------------------------
model_comparison <- map(models, function(m) {
  eng <- extract_fit_engine(m$fit)
  tibble(
    model       = m$name,
    n_terms     = length(coef(eng)) - 1,
    cv_auc      = m$cv_auc,
    test_auc    = roc_auc(m$preds, truth = retained, .pred_returned)$.estimate,
    accuracy_pct = 100 * accuracy_vec(m$preds$retained, m$preds$.pred_class),
    sensitivity = sens_vec(m$preds$retained, m$preds$.pred_class),
    specificity = spec_vec(m$preds$retained, m$preds$.pred_class),
    precision   = precision_vec(m$preds$retained, m$preds$.pred_class),
    aic         = AIC(eng)
  )
}) |> bind_rows()

cat("\nModel comparison (cutoff =", cutoff, "):\n")
print(model_comparison |>
        mutate(across(where(is.numeric), ~ round(.x, 3)),
               accuracy_pct = round(accuracy_pct, 1)),
      width = Inf)
save_table(model_comparison, "model_comparison")

# ROC curves for all five models on the test set
roc_all <- imap(models, function(m, nm) {
  roc_curve(m$preds, truth = retained, .pred_returned) |> mutate(model = nm)
}) |> bind_rows()

# Put each model's test AUC in its legend label
roc_labels <- model_comparison |>
  transmute(model, label = sprintf("%s (AUC = %.3f)", model, test_auc))

roc_all <- roc_all |> left_join(roc_labels, by = "model")

roc_compare_plot <- ggplot(roc_all, aes(x = 1 - specificity, y = sensitivity,
                                        color = label)) +
  geom_path(linewidth = 0.9) +
  geom_abline(linetype = "dashed") +
  coord_equal() +
  labs(title = "ROC curves by model (test set)",
       x = "1 - specificity", y = "Sensitivity", color = NULL) +
  theme_minimal() +
  theme(legend.position = "bottom") +
  guides(color = guide_legend(nrow = 5))

auc_compare_plot <- model_comparison |>
  select(model, cv_auc, test_auc) |>
  pivot_longer(c(cv_auc, test_auc), names_to = "set", values_to = "auc") |>
  mutate(set = recode(set, cv_auc = "Cross-validation (training)",
                      test_auc = "Test set")) |>
  ggplot(aes(x = auc, y = fct_rev(model), color = set)) +
  geom_point(size = 3) +
  geom_text(aes(label = sprintf("%.3f", auc),
                vjust = if_else(set == "Test set", 1.9, -0.9)),
            size = 3.2, show.legend = FALSE) +
  labs(title = "AUC by model", x = "ROC-AUC", y = NULL, color = NULL) +
  theme_minimal()

print(roc_compare_plot)
print(auc_compare_plot)
ggsave("figures/logit_compare_roc.png", roc_compare_plot, width = 8, height = 7)
ggsave("figures/logit_compare_auc.png", auc_compare_plot, width = 9, height = 5.5)

# -----------------------------------------------------------------------------
# B4. Multicollinearity
#     (a) VIF among the predictors actually used by each model
#         (about 1 = no overlap; above 5 or 10 = heavy overlap)
#     (b) Why we did not put the original variables AND the PC scores in one model
# -----------------------------------------------------------------------------
model_vifs <- imap(models, function(m, nm) {
  d <- bake(extract_recipe(m$fit), new_data = m$train) |> select(-any_of("retained"))
  if (ncol(d) < 2) {
    return(tibble(variable = names(d), vif = NA_real_, model = nm))
  }
  vif_table(d) |> mutate(model = nm)
}) |> bind_rows()

cat("\nLargest VIF in each model:\n")
vif_max_by_model <- model_vifs |>
  group_by(model) |>
  summarize(max_vif = max(vif, na.rm = TRUE), .groups = "drop")
print(vif_max_by_model)
save_table(vif_max_by_model, "vif_max_by_model")

cat("\nAll VIFs by model:\n")
vif_by_model <- model_vifs |> select(model, variable, vif)
print(vif_by_model, n = Inf)
save_table(vif_by_model, "vif_by_model")

# (b) PC scores are exact linear combinations of the (logged, standardized)
#     original variables, so adding them next to those variables is redundant.
#     Expect huge or infinite VIFs here.
redundancy_check <- train2 |>
  select(all_of(predictors), all_of(pc_names)) |>
  mutate(across(all_of(predictors), log1p))

cat("\nVIF if original variables AND PC scores were in the same model:\n")
vif_redundancy <- vif_table(redundancy_check)
print(vif_redundancy, n = Inf)
save_table(vif_redundancy, "vif_original_plus_pcs")

# -----------------------------------------------------------------------------
# B5. Do the clusters add anything? Likelihood ratio tests for nested models.
#     A small p-value (say below 0.05) means the bigger model fits significantly
#     better than the smaller one. These tests are on the training data.
# -----------------------------------------------------------------------------
glm_1 <- extract_fit_engine(models[[1]]$fit)
glm_2 <- extract_fit_engine(models[[2]]$fit)
glm_4 <- extract_fit_engine(models[[4]]$fit)
glm_5 <- extract_fit_engine(models[[5]]$fit)

cat("\nDo clusters add to the original variables? (model 1 vs. model 4)\n")
lrt_orig_clusters <- anova(glm_1, glm_4, test = "Chisq")
print(lrt_orig_clusters)
save_table(broom::tidy(lrt_orig_clusters), "lrt_clusters_vs_original")

cat("\nDo clusters add to the PCA scores? (model 2 vs. model 5)\n")
lrt_pca_clusters <- anova(glm_2, glm_5, test = "Chisq")
print(lrt_pca_clusters)
save_table(broom::tidy(lrt_pca_clusters), "lrt_clusters_vs_pca")

# -----------------------------------------------------------------------------
# B6. Odds ratios for the models that use PCA scores and clusters
#     (per 1 standard deviation for PC scores; versus cluster_1 for clusters)
# -----------------------------------------------------------------------------
#     These are odds of RETURNING (flipped by or_returning(), see section 9).
cat("\nOdds ratios of returning, model 2 (PCA scores only):\n")
or_model2 <- or_returning(models[[2]]$fit)
print(or_model2, width = Inf)
save_table(or_model2, "odds_ratios_model2_pca")

cat("\nOdds ratios of returning, model 4 (original variables + clusters):\n")
or_model4 <- or_returning(models[[4]]$fit)
print(or_model4, width = Inf)
save_table(or_model4, "odds_ratios_model4_clusters")

# -----------------------------------------------------------------------------
# B7. Save results
# -----------------------------------------------------------------------------
saveRDS(list(split = split, predictors = predictors, cutoff = cutoff,
             models = models, model_comparison = model_comparison),
        "figures/logistic_models.rds")

# -----------------------------------------------------------------------------
# NEXT:
#   - Check performance within each segment (use the clusters to EVALUATE a
#     model, not to build it): AUC, sensitivity, and specificity by cluster.
# -----------------------------------------------------------------------------
