# %% [markdown]
# # Telco Customer Churn - Model Selection & Evaluation
#
# Building on the Business EDA, this analysis compares machine learning models, evaluates their predictive performance and identifies the most
# suitable approach to support customer retention decisions.

# %% [markdown]
# ## 00. Configuration & Imports
#
# Centralize experimental settings and output paths to ensure reproducibility, consistency and fair model comparison.

# %%
from pathlib import Path

import pandas as pd

DATA_DIR = Path.cwd() / "data"
OUTPUT_DIR = DATA_DIR / "out" / "model_comparison"
FIGURES_DIR = OUTPUT_DIR / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS = 5
TARGET = "Churn Label"
PRIMARY_METRIC = "average_precision"
THRESHOLD = 0.50

pd.set_option("display.max_columns", None)
pd.set_option("display.float_format", "{:,.4f}".format)

# %% [markdown]
# ## 01. Modeling Dataset & Target Definition
#
# Reuse the integrated dataset and eligibility criteria established in the Business EDA. Exclude newly joined customers and define
# a binary target for churn classification.

# %%
df = pd.read_excel(DATA_DIR / "out" / "telco.xlsx")

status = pd.read_excel(
    DATA_DIR / "Telco_customer_churn_status.xlsx",
    usecols=["Customer ID", "Customer Status"],
)

assert set(df["Customer ID"]) == set(status["Customer ID"])

df = df.merge(status, on="Customer ID", validate="one_to_one")

original_population = len(df)

df = df.loc[df["Customer Status"].isin(["Stayed", "Churned"])].copy()

df[TARGET] = df[TARGET].map({"No": 0, "Yes": 1})

assert df[TARGET].notna().all()
assert df[TARGET].eq(df["Customer Status"].eq("Churned").astype(int)).all()

df = (
    df.drop(columns="Customer Status").sort_values("Customer ID").reset_index(drop=True)
)

# %%
population_summary = pd.Series(
    {
        "Original population": original_population,
        "Excluded customers": original_population - len(df),
        "Modeling population": len(df),
        "Stayed": df[TARGET].eq(0).sum(),
        "Churned": df[TARGET].eq(1).sum(),
        "Churn rate (%)": df[TARGET].mean() * 100,
        "Majority baseline (%)": (df[TARGET].value_counts(normalize=True).max() * 100),
    }
)

print(population_summary)

# %% [markdown]
# ## 02. EDA-Driven Feature Selection & Preprocessing
#
# Reuse the existing cleaning architecture and the Business EDA findings to define candidate feature sets. Evaluate geographic information, feature redundancy and predictive contribution.

# %%
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from telco.core.cleaning import (
    BOOLEANS,
    CATEGORICAL_NOMINALS,
    CATEGORICAL_ORDINALS,
    NUMERICALS,
    num_pipeline,
)

geo_numeric = ["Latitude", "Longitude", "Population"]
geo_categorical = ["City", "Zip Code"]

core_numeric = [col for col in NUMERICALS if col not in geo_numeric + ["Zip Code"]]

core_categorical = (
    CATEGORICAL_NOMINALS
    + CATEGORICAL_ORDINALS
    + [col for col in BOOLEANS if col not in ["Under 30", "Senior Citizen"]]
)

core_features = core_numeric + core_categorical

# %% [markdown]
# ### 2.1. Experimental Feature Sets
#
# Define incremental geographic feature sets to assess whether location information improves predictive performance.
# %%
feature_sets = {
    "A - Core": core_features,
    "B - Coordinates": core_features + geo_numeric,
    "C - City": core_features + geo_numeric + ["City"],
    "D - Full Geography": (core_features + geo_numeric + geo_categorical),
}

BASE_FEATURE_SET = "A - Core"

X = df[feature_sets["D - Full Geography"]].copy()
y = df[TARGET].copy()
customer_ids = df["Customer ID"].copy()

# Preserve meaningful categories identified in the Business EDA.
X[["Offer", "Internet Type"]] = X[["Offer", "Internet Type"]].fillna("None")

# Treat postal codes as categorical identifiers.
X["Zip Code"] = (
    X["Zip Code"].astype("Int64").astype("string").fillna("Unknown").astype(str)
)
print("Experimental feature sets:")
print(pd.Series({k: len(v) for k, v in feature_sets.items()}))

# %% [markdown]
# ### 2.2. Preprocessing Pipeline
#
# Build reusable preprocessing pipelines compatible with all candidate classifiers. Fit transformations exclusively on training data to prevent data leakage.


# %%
def make_preprocessor(features):
    numeric = [col for col in features if col in core_numeric + geo_numeric]

    categorical = [col for col in features if col in core_categorical]

    geographic = [col for col in features if col in geo_categorical]

    categorical_pipeline = Pipeline(
        [
            (
                "imputer",
                SimpleImputer(
                    strategy="constant",
                    fill_value="Unknown",
                ),
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    transformers = [
        ("numeric", clone(num_pipeline), numeric),
        ("categorical", categorical_pipeline, categorical),
    ]

    if geographic:
        transformers.append(
            (
                "geographic",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=10,
                    sparse_output=False,
                ),
                geographic,
            )
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )


preprocessor = make_preprocessor(feature_sets[BASE_FEATURE_SET])
print(preprocessor)

# %% [markdown]
# ## 03. Data Splitting & Cross-Validation
#
# Reserve 20% of the eligible population for final evaluation.
# Use stratified five-fold cross-validation on the development set to ensure consistent and fair model comparison.

# %%
from sklearn.model_selection import StratifiedKFold, train_test_split

X_dev, X_test, y_dev, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    stratify=y,
    random_state=RANDOM_STATE,
)

cv = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE,
)

cv_splits = list(cv.split(X_dev, y_dev))

# %%
split_summary = pd.DataFrame(
    {
        "Customers": [len(y_dev), len(y_test)],
        "Stayed": [y_dev.eq(0).sum(), y_test.eq(0).sum()],
        "Churned": [y_dev.sum(), y_test.sum()],
        "Churn Rate (%)": [y_dev.mean() * 100, y_test.mean() * 100],
    },
    index=["Development", "Test"],
)

print(split_summary)

# %%
split_assignments = pd.DataFrame(
    {
        "Customer ID": customer_ids,
        "Set": "Test",
        "Validation Fold": 0,
    }
)

split_assignments.loc[X_dev.index, "Set"] = "Development"

for fold, (_, val_idx) in enumerate(cv_splits, start=1):
    split_assignments.loc[X_dev.index[val_idx], "Validation Fold"] = fold

split_assignments.to_csv(OUTPUT_DIR / "split_assignments.csv", index=False)

print(split_assignments.groupby(["Set", "Validation Fold"]).size())

# %% [markdown]
# ## 04. Baseline & Model Configuration
#
# Define candidate classifiers following the model<nd include a baseline and an unrestricted decision tree to assess potential overfitting.

# %%
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

models = {
    "Dummy Baseline": DummyClassifier(strategy="prior"),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree (Depth 5)": DecisionTreeClassifier(
        max_depth=5, random_state=RANDOM_STATE
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, random_state=RANDOM_STATE
    ),
    "Histogram Gradient Boosting": HistGradientBoostingClassifier(
        random_state=RANDOM_STATE
    ),
    "KNN (25)": KNeighborsClassifier(n_neighbors=25),
    "Decision Tree (Unlimited)": DecisionTreeClassifier(random_state=RANDOM_STATE),
}

print(f"Configured models: {len(models)}")

for name in models:
    print(f" - {name}")

# %% [markdown]
# ## 05. Model Training & Evaluation
#
# Evaluate all candidate models using identical validation folds and classification metrics.
# Store out-of-fold predictions for comparative analysis and interactive reporting.

# %%
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


def calculate_metrics(y_true, y_prob):
    y_pred = (y_prob >= THRESHOLD).astype(int)

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "average_precision": average_precision_score(y_true, y_prob),
        "log_loss": log_loss(y_true, y_prob, labels=[0, 1]),
        "brier_score": brier_score_loss(y_true, y_prob),
    }


# %% [markdown]
# ### 5.1. Cross-Validation Framework
#
# Train independent pipelines within each fold to prevent preprocessing leakage. Record training and validation metrics alongside out-of-fold churn probabilities.


# %%
def evaluate_models(candidates, features):
    results, predictions = [], []
    preprocessing = make_preprocessor(features)

    for name, estimator in candidates.items():
        pipeline = Pipeline(
            [
                ("preprocessor", preprocessing),
                ("classifier", estimator),
            ]
        )

        for fold, (train_idx, val_idx) in enumerate(cv_splits, start=1):
            X_train = X_dev.iloc[train_idx][features]
            X_val = X_dev.iloc[val_idx][features]
            y_train = y_dev.iloc[train_idx]
            y_val = y_dev.iloc[val_idx]

            fitted = clone(pipeline).fit(X_train, y_train)

            for split, X_part, y_part in [
                ("Train", X_train, y_train),
                ("Validation", X_val, y_val),
            ]:
                y_prob = fitted.predict_proba(X_part)[:, 1]

                results.append(
                    {
                        "Model": name,
                        "Fold": fold,
                        "Set": split,
                        **calculate_metrics(y_part, y_prob),
                    }
                )

                if split == "Validation":
                    predictions.append(
                        pd.DataFrame(
                            {
                                "Model": name,
                                "Fold": fold,
                                "Customer ID": customer_ids.loc[
                                    X_part.index
                                ].to_numpy(),
                                "Actual": y_part.to_numpy(),
                                "Probability": y_prob,
                            }
                        )
                    )

        print(f"Completed: {name}", flush=True)

    return pd.DataFrame(results), pd.concat(predictions, ignore_index=True)


# %% [markdown]
# ### 05.2. Experiment 1 - Algorithm Comparison
#
# Establish a common performance benchmark using the core feature set before introducing geographic features or hyperparameter optimization.

# %%
cv_results, oof_predictions = evaluate_models(models, feature_sets[BASE_FEATURE_SET])

cv_results.to_csv(OUTPUT_DIR / "cross_validation_results.csv", index=False)

oof_predictions.to_csv(OUTPUT_DIR / "oof_predictions.csv", index=False)

print(f"\nEvaluation records: {len(cv_results):,}")
print(f"Out-of-fold predictions: {len(oof_predictions):,}")

print("\nValidation results - Average Precision:")
print(
    cv_results.loc[cv_results["Set"].eq("Validation")]
    .groupby("Model")[PRIMARY_METRIC]
    .mean()
    .sort_values(ascending=False)
)

# %% [markdown]
# ## 06. Comparative Performance & Overfitting
#
# Compare mean validation performance, fold variability and training-validation gaps to identify promising candidates.

# %%
validation = cv_results.loc[cv_results["Set"].eq("Validation")]
training = cv_results.loc[cv_results["Set"].eq("Train")]

metric_cols = list(calculate_metrics(y_dev, y_dev.to_numpy()))

val_mean = validation.groupby("Model")[metric_cols].mean()
val_std = validation.groupby("Model")[metric_cols].std()
train_mean = training.groupby("Model")[metric_cols].mean()

comparison = val_mean.sort_values(PRIMARY_METRIC, ascending=False)

comparison.to_csv(OUTPUT_DIR / "model_comparison.csv")
val_std.to_csv(OUTPUT_DIR / "validation_std.csv")

print("\nModel Comparison - Validation Metrics:")
print(comparison.to_string())
# %% [markdown]
# ### 6.1. Overfitting and Model Stability
#
# Compare training and validation performance and measure variability across validation folds.

# %%
overfitting = pd.DataFrame(
    {
        "Train AP": train_mean[PRIMARY_METRIC],
        "Validation AP": val_mean[PRIMARY_METRIC],
        "Validation SD": val_std[PRIMARY_METRIC],
    }
)

overfitting["AP Gap"] = overfitting["Train AP"] - overfitting["Validation AP"]

overfitting = overfitting.sort_values("Validation AP", ascending=False)

overfitting.to_csv(OUTPUT_DIR / "overfitting_analysis.csv")

print("\nOverfitting & Stability Analysis:")
print(overfitting.to_string())

# %%
import matplotlib.pyplot as plt

ax = overfitting[["Train AP", "Validation AP"]].plot.barh(
    figsize=(10, 5),
    color=["#B0B0B0", "#444444"],
    width=0.75,
)

ax.invert_yaxis()
ax.set_xlim(0, 1)
ax.set_xlabel("Average Precision")
ax.set_ylabel("")
ax.set_title(
    "Model Performance | Training vs Validation",
    loc="left",
    fontweight="bold",
)

ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, loc="lower right")

plt.tight_layout()
plt.savefig(
    FIGURES_DIR / "train_validation_comparison.png",
    dpi=150,
    bbox_inches="tight",
)
plt.show()

# %% [markdown]
# ## 07. Feature Ablation & Engineering
#
# Reassess EDA-driven hypotheses on development data using identical validation folds across all predictive models.
# %%
predictive_models = {
    name: model for name, model in models.items() if name != "Dummy Baseline"
}

temporal_features = [col for col in core_features if col.startswith("Total ")] + [
    "Tenure in Months",
    "Number of Referrals",
    "Referred a Friend",
    "Avg Monthly Long Distance Charges",
    "Avg Monthly GB Download",
]

demographic_features = [
    "Age",
    "Gender",
    "Married",
    "Dependents",
    "Number of Dependents",
]

feature_sets.update(
    {
        "E - Financial": [col for col in core_features if col != "Total Revenue"],
        "F - Temporal Sensitivity": [
            col for col in core_features if col not in temporal_features
        ],
        "G - No Demographics": [
            col for col in core_features if col not in demographic_features
        ],
    }
)
# %% [markdown]
# ### 7.1. Feature Engineering
#
# Introduce explicit contract interactions identified in the EDA without using target-derived information.


# %%
def add_engineered_features(data):
    data = data.copy()

    tenure_group = pd.cut(
        data["Tenure in Months"],
        bins=[0, 6, 12, 24, 48, float("inf")],
        labels=["0-6", "7-12", "13-24", "25-48", "49+"],
        include_lowest=True,
    )

    contract = data["Contract"].astype("string").fillna("Unknown")
    internet = data["Internet Type"].astype("string").fillna("Unknown")
    tenure = tenure_group.astype("string").fillna("Unknown")

    data["Contract_Tenure"] = (contract + " | " + tenure).astype(str)
    data["Contract_Internet"] = (contract + " | " + internet).astype(str)

    return data


engineered_features = ["Contract_Tenure", "Contract_Internet"]

X_dev = add_engineered_features(X_dev)

core_categorical = list(dict.fromkeys(core_categorical + engineered_features))

feature_sets["H - Engineered"] = core_features + engineered_features

print(pd.Series({k: len(v) for k, v in feature_sets.items()}))

# %% [markdown]
# ### Extended Feature Ablation
#
# Assess the incremental predictive contribution of pricing and financial information, and combine promising features identified in previous experiments.

# %%
financial_features = [col for col in core_features if col.startswith("Total ")] + [
    "Monthly Charge",
    "Avg Monthly Long Distance Charges",
]

feature_sets.update(
    {
        "I - No Monthly Charge": [
            col for col in core_features if col != "Monthly Charge"
        ],
        "J - No Financial Features": [
            col for col in core_features if col not in financial_features
        ],
        "K - Combined Features": [
            col for col in feature_sets["C - City"] if col != "Total Revenue"
        ]
        + engineered_features,
    }
)

# %% [markdown]
# ### 7.2. Feature Ablation Experiments
#
# Reuse the original core results and evaluate every alternative feature set across all six predictive classifiers.

# %%
ablation_results = [
    cv_results.loc[cv_results["Model"].isin(predictive_models)].assign(
        **{"Feature Set": BASE_FEATURE_SET}
    )
]

ablation_predictions = [
    oof_predictions.loc[oof_predictions["Model"].isin(predictive_models)].assign(
        **{"Feature Set": BASE_FEATURE_SET}
    )
]

for feature_name, features in feature_sets.items():
    if feature_name == BASE_FEATURE_SET:
        continue

    print(f"\nExperiment: {feature_name}")

    results, predictions = evaluate_models(predictive_models, features)

    ablation_results.append(results.assign(**{"Feature Set": feature_name}))
    ablation_predictions.append(predictions.assign(**{"Feature Set": feature_name}))

ablation_results = pd.concat(ablation_results, ignore_index=True)
ablation_predictions = pd.concat(ablation_predictions, ignore_index=True)

ablation_results.to_csv(OUTPUT_DIR / "feature_ablation_results.csv", index=False)

ablation_predictions.to_csv(
    OUTPUT_DIR / "feature_ablation_predictions.csv", index=False
)

# %% [markdown]
# ### 7.3. Feature Contribution Analysis
#
# Compare feature sets against the core benchmark using paired validation folds and average precision.
# %%
ablation_val = ablation_results.loc[ablation_results["Set"].eq("Validation")]

ablation_matrix = ablation_val.pivot_table(
    index="Model",
    columns="Feature Set",
    values=PRIMARY_METRIC,
).reindex(columns=list(feature_sets))

ablation_matrix = ablation_matrix.sort_values(BASE_FEATURE_SET, ascending=False)

ablation_delta = ablation_matrix.sub(ablation_matrix[BASE_FEATURE_SET], axis=0) * 100

ablation_matrix.to_csv(OUTPUT_DIR / "feature_ablation.csv")
ablation_delta.to_csv(OUTPUT_DIR / "feature_ablation_delta.csv")

print("\nFeature Ablation - Average Precision:")
print(ablation_matrix.to_string())
print("\nPerformance Change vs Core (pp):")
print(ablation_delta.round(2).to_string())
# %%
paired = ablation_val.pivot(
    index=["Model", "Fold"],
    columns="Feature Set",
    values=PRIMARY_METRIC,
)

paired_delta = paired.sub(paired[BASE_FEATURE_SET], axis=0) * 100

paired_delta.groupby("Model").agg(["mean", "std"]).to_csv(
    OUTPUT_DIR / "feature_ablation_stability.csv"
)

# %% [markdown]
# ## 08. Hyperparameter Optimization
#
# Optimize the leading classifiers under both high-performing and temporally restricted feature configurations.

# %%
feature_comparisons = pd.DataFrame(
    {
        "ZIP Code Contribution": (paired["D - Full Geography"] - paired["C - City"])
        * 100,
        "Combined vs Engineered": (
            paired["K - Combined Features"] - paired["H - Engineered"]
        )
        * 100,
    }
)

print("\nPaired Feature Improvements (pp):")
print(feature_comparisons.groupby("Model").agg(["mean", "std"]))

# %% [markdown]
# ### 8.1. Hyperparameter Search Space
#
# Define compact search spaces focused on regularization, model complexity and generalization performance.

# %%
from sklearn.model_selection import GridSearchCV

param_grids = {
    "Histogram Gradient Boosting": {
        "classifier__max_leaf_nodes": [15, 31],
        "classifier__min_samples_leaf": [20, 40],
        "classifier__l2_regularization": [0.0, 1.0],
    },
    "Random Forest": {
        "classifier__max_depth": [None, 12],
        "classifier__min_samples_leaf": [1, 4, 8],
        "classifier__max_features": ["sqrt", 0.5],
    },
    "Logistic Regression": {
        "classifier__C": [0.01, 0.1, 1.0, 10.0, 100.0],
    },
}

tuning_candidates = {
    "Histogram Gradient Boosting": ["D - Full Geography", "F - Temporal Sensitivity"],
    "Random Forest": ["D - Full Geography", "F - Temporal Sensitivity"],
    "Logistic Regression": ["K - Combined Features", "F - Temporal Sensitivity"],
}
# %% [markdown]
# ### 8.2. Hyperparameter Optimization
#
# Select hyperparameters using mean validation average precision.
# Reevaluate selected configurations using all nine metrics and retain out-of-fold predictions for business evaluation.

# %%
tuned_models = {}
tuning_summary = []
search_history = []
tuned_results, tuned_predictions = [], []

for name, selected_sets in tuning_candidates.items():
    for feature_name in selected_sets:
        features = feature_sets[feature_name]

        pipeline = Pipeline(
            [
                ("preprocessor", make_preprocessor(features)),
                ("classifier", clone(models[name])),
            ]
        )

        search = GridSearchCV(
            pipeline,
            param_grids[name],
            scoring=PRIMARY_METRIC,
            cv=cv_splits,
            n_jobs=2,
            refit=False,
            error_score="raise",
        )

        search.fit(X_dev[features], y_dev)

        best_params = {
            key.replace("classifier__", ""): value
            for key, value in search.best_params_.items()
        }

        estimator = clone(models[name]).set_params(**best_params)
        tuned_models[(name, feature_name)] = estimator

        results, predictions = evaluate_models({name: estimator}, features)

        tuned_results.append(results.assign(**{"Feature Set": feature_name}))
        tuned_predictions.append(predictions.assign(**{"Feature Set": feature_name}))

        search_history.append(
            pd.DataFrame(search.cv_results_).assign(
                Model=name, **{"Feature Set": feature_name}
            )
        )

        tuning_summary.append(
            {
                "Model": name,
                "Feature Set": feature_name,
                "Best Parameters": str(best_params),
                "Original AP": ablation_matrix.loc[name, feature_name],
                "Tuned AP": search.best_score_,
            }
        )

        print(f"Optimized: {name} | {feature_name}")

# %% [markdown]
# ### 08.3. Optimization Results
#
# Compare original and optimized performance, including validation variability and training-validation gaps.
# %%
tuned_results = pd.concat(tuned_results, ignore_index=True)
tuned_predictions = pd.concat(tuned_predictions, ignore_index=True)
search_history = pd.concat(search_history, ignore_index=True)

tuning_summary = pd.DataFrame(tuning_summary)

tuning_summary["Improvement (pp)"] = (
    tuning_summary["Tuned AP"] - tuning_summary["Original AP"]
) * 100

tuned_stats = tuned_results.pivot_table(
    index=["Model", "Feature Set"],
    columns="Set",
    values=PRIMARY_METRIC,
).reset_index()

tuned_stats["AP Gap"] = tuned_stats["Train"] - tuned_stats["Validation"]

tuning_summary = tuning_summary.merge(
    tuned_stats, on=["Model", "Feature Set"]
).sort_values("Tuned AP", ascending=False)

for filename, data in {
    "tuning_summary": tuning_summary,
    "hyperparameter_search": search_history,
    "tuned_cv_results": tuned_results,
    "tuned_oof_predictions": tuned_predictions,
}.items():
    data.to_csv(OUTPUT_DIR / f"{filename}.csv", index=False)

print("\nHyperparameter Optimization Results:")
print(tuning_summary.drop(columns="Best Parameters").to_string(index=False))

print("\nSelected Hyperparameters:")
print(
    tuning_summary[["Model", "Feature Set", "Best Parameters"]].to_string(index=False)
)

# %% [markdown]
# ## 09. Business-Oriented Evaluation
#
# Translate out-of-fold churn predictions into actionable retention strategies under different operational constraints.

# %%
business_data = tuned_predictions.merge(
    df[["Customer ID", "Monthly Charge"]],
    on="Customer ID",
    validate="many_to_one",
)

assert business_data["Monthly Charge"].notna().all()

business_data["Revenue Exposure"] = (
    business_data["Actual"] * business_data["Monthly Charge"]
)

CAMPAIGN_CAPACITIES = [5, 10, 20, 30]

# %% [markdown]
# ### 9.1. Threshold Optimization
#
# Explore the precision-recall trade-off and identify the threshold that maximizes F1 on development predictions.

# %%
threshold_records = []

for (name, feature_name), group in business_data.groupby(["Model", "Feature Set"]):
    actual = group["Actual"].to_numpy()
    probability = group["Probability"].to_numpy()

    for step in range(5, 96):
        threshold = step / 100
        predicted = probability >= threshold

        threshold_records.append(
            {
                "Model": name,
                "Feature Set": feature_name,
                "Threshold": threshold,
                "Contacts": predicted.sum(),
                "Contact Rate (%)": predicted.mean() * 100,
                "TP": actual[predicted].sum(),
                "FP": predicted.sum() - actual[predicted].sum(),
                "Precision": precision_score(actual, predicted, zero_division=0),
                "Recall": recall_score(actual, predicted),
                "F1": f1_score(actual, predicted),
            }
        )

threshold_results = pd.DataFrame(threshold_records)

best_thresholds = threshold_results.sort_values(
    ["F1", "Threshold"], ascending=False
).drop_duplicates(["Model", "Feature Set"])

threshold_summary = pd.concat(
    [
        threshold_results.loc[threshold_results["Threshold"].eq(0.5)].assign(
            Strategy="Default"
        ),
        best_thresholds.assign(Strategy="Optimized"),
    ],
    ignore_index=True,
).sort_values(["Model", "Feature Set", "Strategy"])

threshold_results.to_csv(OUTPUT_DIR / "threshold_analysis.csv", index=False)

threshold_summary.to_csv(OUTPUT_DIR / "threshold_summary.csv", index=False)

print("\nThreshold Optimization:")
print(threshold_summary.to_string(index=False))

# %% [markdown]
# ### 09.2. Lift, Gains and Revenue Exposure
#
# Rank customers by predicted churn probability and evaluate campaign effectiveness under different contact capacities.

# %%
campaign_records = []

for (name, feature_name), group in business_data.groupby(["Model", "Feature Set"]):
    ranked = group.sort_values(
        ["Probability", "Customer ID"],
        ascending=[False, True],
    )

    churn_cumsum = ranked["Actual"].cumsum().to_numpy()
    revenue_cumsum = ranked["Revenue Exposure"].cumsum().to_numpy()

    total = len(ranked)
    total_churn = churn_cumsum[-1]
    total_revenue = revenue_cumsum[-1]

    for capacity in range(1, 101):
        k = (total * capacity + 99) // 100

        captured = churn_cumsum[k - 1]
        revenue = revenue_cumsum[k - 1]
        random_expected = k / total * total_churn

        campaign_records.append(
            {
                "Model": name,
                "Feature Set": feature_name,
                "Capacity (%)": capacity,
                "Contacts": k,
                "Churn Captured": captured,
                "False Positives": k - captured,
                "Random Expected": random_expected,
                "Precision": captured / k,
                "Recall": captured / total_churn,
                "Lift": captured / random_expected,
                "Revenue Captured": revenue,
                "Revenue Capture (%)": revenue / total_revenue * 100,
            }
        )

campaign_results = pd.DataFrame(campaign_records)

campaign_results.to_csv(OUTPUT_DIR / "campaign_simulation.csv", index=False)

# %% [markdown]
# ### 09.3. Business Performance Comparison
#
# Compare customer capture, campaign efficiency and revenue exposure across selected operational capacities.

# %%
campaign_summary = campaign_results.loc[
    campaign_results["Capacity (%)"].isin(CAMPAIGN_CAPACITIES)
].sort_values(
    ["Capacity (%)", "Churn Captured"],
    ascending=[True, False],
)

campaign_summary.to_csv(OUTPUT_DIR / "campaign_summary.csv", index=False)

for capacity in CAMPAIGN_CAPACITIES:
    print(f"\nRetention Campaign - Top {capacity}%:")

    print(
        campaign_summary.loc[
            campaign_summary["Capacity (%)"].eq(capacity),
            [
                "Model",
                "Feature Set",
                "Contacts",
                "Churn Captured",
                "False Positives",
                "Precision",
                "Recall",
                "Lift",
                "Revenue Captured",
                "Revenue Capture (%)",
            ],
        ].to_string(index=False)
    )
# %% [markdown]
# ### 9.4. Robustness and Selection Bias Control
#
# Investigate potential leakage indicators and evaluate model selection through nested cross-validation.

# %%
forbidden_features = [
    "Customer ID",
    "Customer Status",
    "Churn Label",
    "Churn Value",
    "Churn Score",
    "Churn Category",
    "Churn Reason",
    "Satisfaction Score",
    "CLTV",
]

for name, features in feature_sets.items():
    assert not set(features).intersection(forbidden_features), name

print("Direct leakage feature check: PASSED")

print(
    "Duplicate feature profiles:",
    X_dev[core_features].duplicated(keep=False).sum(),
)

audit_features = [
    "Tenure in Months",
    "Monthly Charge",
    "Total Charges",
    "Total Refunds",
    "Total Revenue",
    "Number of Referrals",
]

audit_data = business_data.loc[
    business_data["Feature Set"].eq("D - Full Geography"),
    ["Model", "Customer ID", "Actual", "Probability"],
].merge(
    df[["Customer ID"] + audit_features],
    on="Customer ID",
    validate="many_to_one",
)

audit_data["Risk Group"] = "Remaining Customers"

for name, group in audit_data.groupby("Model"):
    k = (len(group) + 9) // 10
    top_ids = group.nlargest(k, "Probability").index
    audit_data.loc[top_ids, "Risk Group"] = "Top 10%"

leakage_audit = audit_data.groupby(["Model", "Risk Group", "Actual"])[
    audit_features
].median()

leakage_audit.to_csv(OUTPUT_DIR / "leakage_audit.csv")

print("\nPotential Leakage Indicators:")
print(leakage_audit.to_string())

# %% [markdown]
# ### 9.4.1. Nested Cross-Validation Configuration
#
# Separate model selection from performance estimation.
# Repeat feature and hyperparameter selection within each outer fold.

# %%
from sklearn.model_selection import cross_val_predict

INNER_SPLITS = 3

TEMPORAL_SET = "F - Temporal Sensitivity"

main_feature_sets = [name for name in feature_sets if name != TEMPORAL_SET]

nested_candidates = list(tuning_candidates)


def nested_pipeline(model_name, feature_name):
    return Pipeline(
        [
            (
                "preprocessor",
                make_preprocessor(feature_sets[feature_name]),
            ),
            ("classifier", clone(models[model_name])),
        ]
    )


def select_threshold(actual, probability):
    return (
        max(
            range(5, 96),
            key=lambda step: (
                f1_score(
                    actual,
                    probability >= step / 100,
                    zero_division=0,
                ),
                step,
            ),
        )
        / 100
    )


# %% [markdown]
# ### 9.4.2. Nested Model Selection and Evaluation
#
# Select features, hyperparameters and thresholds using inner folds only.
# Evaluate the selected pipeline on the outer fold.

# %%
nested_records = []
nested_predictions = []

for fold, (train_idx, val_idx) in enumerate(cv_splits, start=1):
    X_train = X_dev.iloc[train_idx]
    X_val = X_dev.iloc[val_idx]
    y_train = y_dev.iloc[train_idx]
    y_val = y_dev.iloc[val_idx]

    inner_cv = StratifiedKFold(
        n_splits=INNER_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE + fold,
    )

    inner_splits = list(inner_cv.split(X_train, y_train))

    for name in nested_candidates:
        feature_search = GridSearchCV(
            nested_pipeline(name, main_feature_sets[0]),
            {
                "preprocessor": [
                    make_preprocessor(feature_sets[fs]) for fs in main_feature_sets
                ]
            },
            scoring=PRIMARY_METRIC,
            cv=inner_splits,
            n_jobs=2,
            refit=False,
            error_score="raise",
        )

        feature_search.fit(X_train, y_train)

        selected_set = main_feature_sets[feature_search.best_index_]

        for track, feature_name in [
            ("Main", selected_set),
            ("Temporal", TEMPORAL_SET),
        ]:
            features = feature_sets[feature_name]

            pipeline = nested_pipeline(name, feature_name)

            search = GridSearchCV(
                pipeline,
                param_grids[name],
                scoring=PRIMARY_METRIC,
                cv=inner_splits,
                n_jobs=2,
                refit=False,
                error_score="raise",
            )

            search.fit(X_train[features], y_train)

            selected_pipeline = clone(pipeline).set_params(**search.best_params_)

            inner_prob = cross_val_predict(
                selected_pipeline,
                X_train[features],
                y_train,
                cv=inner_splits,
                method="predict_proba",
                n_jobs=2,
            )[:, 1]

            threshold = select_threshold(y_train, inner_prob)

            selected_pipeline.fit(X_train[features], y_train)

            probability = selected_pipeline.predict_proba(X_val[features])[:, 1]

            predicted = probability >= threshold

            metadata = {
                "Model": name,
                "Track": track,
                "Feature Set": feature_name,
                "Outer Fold": fold,
                "Threshold": threshold,
            }

            nested_records.append(
                {
                    **metadata,
                    "Inner AP": search.best_score_,
                    "Best Parameters": str(search.best_params_),
                    **calculate_metrics(y_val, probability),
                    "Optimized F1": f1_score(y_val, predicted),
                    "Optimized Precision": precision_score(
                        y_val, predicted, zero_division=0
                    ),
                    "Optimized Recall": recall_score(y_val, predicted),
                }
            )

            nested_predictions.append(
                pd.DataFrame(
                    {
                        **metadata,
                        "Customer ID": customer_ids.loc[X_val.index].to_numpy(),
                        "Actual": y_val.to_numpy(),
                        "Probability": probability,
                        "Predicted": predicted.astype(int),
                    }
                )
            )

            print(
                f"Outer Fold {fold} | {name} | {track} | {feature_name}",
                flush=True,
            )

nested_results = pd.DataFrame(nested_records)

nested_predictions = pd.concat(nested_predictions, ignore_index=True)

# %% [markdown]
# ### 9.4.3. Robust Performance Estimation
#
# Evaluate individual model families and an adaptive selection strategy based exclusively on inner validation performance.

# %%
selection_keys = ["Model", "Track", "Outer Fold"]

inner_winners = nested_results.sort_values("Inner AP", ascending=False).drop_duplicates(
    ["Track", "Outer Fold"]
)

selected_results = inner_winners.assign(
    **{"Selected Model": inner_winners["Model"]},
    Model="Inner-selected model",
)

selected_predictions = nested_predictions.merge(
    inner_winners[selection_keys],
    on=selection_keys,
    validate="many_to_one",
)

selected_predictions["Selected Model"] = selected_predictions["Model"]
selected_predictions["Model"] = "Inner-selected model"

nested_results = pd.concat(
    [nested_results, selected_results],
    ignore_index=True,
)

nested_predictions = pd.concat(
    [nested_predictions, selected_predictions],
    ignore_index=True,
)

nested_summary = (
    nested_results.groupby(["Model", "Track"])
    .agg(
        AP=("average_precision", "mean"),
        AP_SD=("average_precision", "std"),
        ROC_AUC=("roc_auc", "mean"),
        F1_Default=("f1", "mean"),
        F1_Optimized=("Optimized F1", "mean"),
        Precision=("Optimized Precision", "mean"),
        Recall=("Optimized Recall", "mean"),
        Brier=("brier_score", "mean"),
    )
    .reset_index()
)

reference = tuning_summary.assign(
    Track=tuning_summary["Feature Set"].map(
        lambda fs: "Temporal" if fs == TEMPORAL_SET else "Main"
    )
)

robustness_comparison = nested_summary.merge(
    reference[["Model", "Track", "Tuned AP"]],
    on=["Model", "Track"],
    how="left",
)

robustness_comparison["AP Change (pp)"] = (
    robustness_comparison["AP"] - robustness_comparison["Tuned AP"]
) * 100

selection_frequency = nested_results.groupby(["Model", "Track", "Feature Set"]).size()

print("\nNested Cross-Validation Results:")
print(robustness_comparison.to_string(index=False))

print("\nFeature Selection Frequency:")
print(selection_frequency.to_string())

print("\nInner-selected Algorithms:")
print(inner_winners.groupby(["Track", "Model"]).size())

# %% [markdown]
# ### 9.4.4. Robust Business Evaluation
#
# Evaluate contact capacity within each outer fold and aggregate campaign outcomes without mixing probability rankings.

# %%
nested_business = nested_predictions.merge(
    df[["Customer ID", "Monthly Charge"]],
    on="Customer ID",
    validate="many_to_one",
)

nested_business["Revenue Exposure"] = (
    nested_business["Actual"] * nested_business["Monthly Charge"]
)

exploratory_business = business_data.assign(
    Track=business_data["Feature Set"].map(
        lambda fs: "Temporal" if fs == TEMPORAL_SET else "Main"
    ),
    **{"Outer Fold": business_data["Fold"]},
)


def evaluate_fold_campaigns(data):
    records = []

    for (name, track, fold), group in data.groupby(["Model", "Track", "Outer Fold"]):
        ranked = group.sort_values(
            ["Probability", "Customer ID"],
            ascending=[False, True],
        )

        for capacity in CAMPAIGN_CAPACITIES:
            k = (len(group) * capacity + 99) // 100
            contacted = ranked.head(k)

            records.append(
                {
                    "Model": name,
                    "Track": track,
                    "Capacity (%)": capacity,
                    "Contacts": k,
                    "Churn Captured": contacted["Actual"].sum(),
                    "Total Churn": group["Actual"].sum(),
                    "Random Expected": (k / len(group) * group["Actual"].sum()),
                    "Revenue Captured": (contacted["Revenue Exposure"].sum()),
                    "Total Exposure": group["Revenue Exposure"].sum(),
                }
            )

    result = (
        pd.DataFrame(records)
        .groupby(
            ["Model", "Track", "Capacity (%)"],
            as_index=False,
        )
        .sum()
    )

    result["False Positives"] = result["Contacts"] - result["Churn Captured"]

    result["Precision"] = result["Churn Captured"] / result["Contacts"]

    result["Recall"] = result["Churn Captured"] / result["Total Churn"]

    result["Lift"] = result["Churn Captured"] / result["Random Expected"]

    result["Revenue Capture (%)"] = (
        result["Revenue Captured"] / result["Total Exposure"] * 100
    )

    return result


robust_campaigns = pd.concat(
    [
        evaluate_fold_campaigns(exploratory_business).assign(Evaluation="Exploratory"),
        evaluate_fold_campaigns(nested_business).assign(Evaluation="Nested CV"),
    ],
    ignore_index=True,
)

print("\nRobust Business Evaluation - Top 10% and 20%:")

print(
    robust_campaigns.loc[
        robust_campaigns["Capacity (%)"].isin([10, 20])
        & robust_campaigns["Evaluation"].eq("Nested CV"),
        [
            "Model",
            "Track",
            "Capacity (%)",
            "Contacts",
            "Churn Captured",
            "Precision",
            "Recall",
            "Lift",
            "Revenue Capture (%)",
        ],
    ].to_string(index=False)
)

for filename, data in {
    "nested_cv_results": nested_results,
    "nested_oof_predictions": nested_predictions,
    "nested_summary": robustness_comparison,
    "nested_campaigns": robust_campaigns,
    "nested_model_selection": inner_winners,
}.items():
    data.to_csv(OUTPUT_DIR / f"{filename}.csv", index=False)
