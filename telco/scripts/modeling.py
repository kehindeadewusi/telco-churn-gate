# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: edsb26-g3 (3.13.7)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Model v2: Training, Shortlisting, Tuning & Evaluation
#
# Follows the exact structure in `TODO.md`:
# 1. Data Preprocessing & Cleaning
# 2. Feature Engineering & Selection
# 3. Model Selection & Training (baselines, CV, overfitting check, error analysis)
# 4. Evaluation & Tuning (cross-fold search, ensembling, single final test eval)

# %%
# pick up edits to core modules without restarting the kernel
# %load_ext autoreload
# %autoreload 2

import numpy as np
import pandas as pd

from telco.core.cleaning import (
    BOOLEANS,
    CATEGORICAL_NOMINALS,
    CATEGORICAL_ORDINALS,
    NUMERICALS,
    TARGET,
)
from telco.core.features import ENGINEERED_NUMERICALS, compute_feature_importance
from telco.core.modeling import (
    RANDOM_STATE,
    analyze_errors,
    build_pipeline,
    get_candidate_models,
    shortlist_models,
    split_data,
    train_model,
)
from telco.core.paths import DEFAULT_MERGED_FILE

np.random.seed(RANDOM_STATE)

# %% [markdown]
# ## 1. Data Preprocessing & Cleaning
#
# Load the merged dataset via portable paths and immediately hold out a
# stratified 20% test split (73.5% No / 26.5% Yes). All exploration, feature
# selection, shortlisting, and tuning happen strictly on `train_split`.

# %%
df = pd.read_excel(DEFAULT_MERGED_FILE, keep_default_na=False, na_values=[""])
train_split, test_split = split_data(df)

X_train = train_split.drop(columns=[TARGET])
y_train = train_split[TARGET]

print(f"Train size: {len(train_split)} | Test size: {len(test_split)}")
print(
    f"Features -> {len(NUMERICALS)} numericals, {len(CATEGORICAL_NOMINALS)} nominals, "
    f"{len(CATEGORICAL_ORDINALS)} ordinals, {len(BOOLEANS)} booleans"
)

# %% [markdown]
# ## 2. Feature Engineering & Selection
#
# Compare 5-fold CV PR-AUC with vs. without the domain-engineered features
# (`ENGINEERED_NUMERICALS`) from `telco/core/features.py`.

# %%
print("Engineered features:", ENGINEERED_NUMERICALS)
cv_without_fe = shortlist_models(X_train, y_train, use_feature_engineering=False)
cv_with_fe = shortlist_models(X_train, y_train, use_feature_engineering=True)

print("\n--- CV Comparison WITH Feature Engineering ---")
print(cv_with_fe.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

# %% [markdown]
# ## 3. Model Selection & Training
#
# Candidate models include an unrestricted `DecisionTreeClassifier` to quantify
# overfitting (`overfit_gap = train_pr_auc - val_pr_auc`) alongside regularized
# trees, linear, distance-based (KNN), bagging, and boosting models.

# %%
top_model_name = next(
    m
    for m in cv_with_fe["model"].tolist()
    if m not in {"dummy", "decision_tree_unrestricted"}
)
top_baseline = build_pipeline(get_candidate_models()[top_model_name])

error_reports = analyze_errors(top_baseline, X_train, y_train)
for segment, table in error_reports.items():
    print(f"\nOut-of-fold error breakdown by {segment} ({top_model_name}):")
    print(table)

# %%
# Permutation importance on an internal validation split (never using test_split)
inner_train, inner_val = split_data(train_split, test_size=0.2)
top_baseline.fit(inner_train.drop(columns=[TARGET]), inner_train[TARGET])
importance_df = compute_feature_importance(
    top_baseline,
    inner_val.drop(columns=[TARGET]),
    inner_val[TARGET],
)
print("\nTop 15 features by validation PR-AUC permutation importance:")
print(importance_df.head(15).to_string(index=False))

# %% [markdown]
# ## 4. Evaluation & Tuning
#
# Tune the top 3 shortlisted models with cross-fold `RandomizedSearchCV`
# optimizing PR-AUC, compare a soft-voting ensemble against the best single
# tuned model, tune the decision threshold inside CV, and run a **single final
# evaluation** on the untouched 20% test split.

# %%
model_pipeline, held_out_test, metrics = train_model(tune=True)
print("\nFinal Model v2 Test Metrics:")
for key, value in metrics.items():
    print(f"  {key}: {value}")
