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
# # 1. Data Preprocessing & Cleaning
#
# Centralizes cleaning, imputation, encoding, and scaling logic so the exact
# same preprocessing pipeline is used during cross-validation, training, and
# production inference.
#
# ## Key Decisions (from `business_eda.py`)
# - `Offer` (~55% missing) and `Internet Type` (~21.7% missing) originally
#   contained the string `"None"` which `pandas.read_excel()` parses as `NaN`.
#   We explicitly impute nominals with `"None"` before one-hot encoding.
# - `Contract` is ordinal (`Month-to-Month` < `One Year` < `Two Year`) and
#   encoded with `OrdinalEncoder` so both tree and linear/KNN models use its order.
# - Active `Yes`/`No` boolean columns are encoded as `0`/`1` via `OrdinalEncoder`.
# - `Customer ID`, `City`, `Zip Code`, `Under 30`, and `Senior Citizen` are
#   intentionally dropped (`Latitude`/`Longitude` replace `City`/`Zip Code`;
#   `Age` replaces `Under 30` and `Senior Citizen`).

# %%
from collections.abc import Sequence

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

NUMERICALS = [
    "Age",
    "Number of Dependents",
    "Number of Referrals",
    "Tenure in Months",
    "Avg Monthly Long Distance Charges",
    "Avg Monthly GB Download",
    "Monthly Charge",
    "Total Charges",
    "Total Refunds",
    "Total Extra Data Charges",
    "Total Long Distance Charges",
    "Total Revenue",
    "Latitude",
    "Longitude",
    "Population",
]

CATEGORICAL_NOMINALS = [
    "Gender",
    "Offer",
    "Internet Type",
    "Payment Method",
]

CATEGORICAL_ORDINALS = ["Contract"]
CONTRACT_ORDER = ["Month-to-Month", "One Year", "Two Year"]

BOOLEANS = [
    "Married",
    "Phone Service",
    "Multiple Lines",
    "Internet Service",
    "Online Security",
    "Online Backup",
    "Device Protection Plan",
    "Premium Tech Support",
    "Streaming TV",
    "Streaming Movies",
    "Streaming Music",
    "Unlimited Data",
    "Paperless Billing",
]

DROPPED_FEATURES = [
    "Customer ID",
    "City",
    "Zip Code",
    "Under 30",
    "Senior Citizen",
    "Dependents",
    "Referred a Friend",
]

TARGET = "Churn Label"

REQUIRED_FEATURES = NUMERICALS + CATEGORICAL_NOMINALS + CATEGORICAL_ORDINALS + BOOLEANS


def validate_input(df: pd.DataFrame) -> None:
    """Validate that an inference DataFrame contains all required features.

    Raises ``ValueError`` listing any missing columns so callers (such as
    ``classify.py`` or a Gradio app) fail fast with an actionable message.
    """
    missing = [col for col in REQUIRED_FEATURES if col not in df.columns]
    if missing:
        raise ValueError(
            f"Input DataFrame is missing {len(missing)} required feature(s): "
            f"{', '.join(missing)}"
        )


def build_preprocessor(
    engineered_numericals: Sequence[str] | None = None,
) -> ColumnTransformer:
    """Build an unfitted ``ColumnTransformer`` for Model v2 preprocessing.

    Parameters
    ----------
    engineered_numericals:
        Optional additional numerical column names produced by
        ``TelcoFeatureEngineer`` ahead of this transformer in the pipeline.
    """
    numerical_cols = list(NUMERICALS) + list(engineered_numericals or [])

    num_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    nom_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="None")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    ord_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OrdinalEncoder(
                    categories=[CONTRACT_ORDER],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )

    bool_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OrdinalEncoder(
                    categories=[["No", "Yes"]] * len(BOOLEANS),
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", num_pipeline, numerical_cols),
            ("nominals", nom_pipeline, CATEGORICAL_NOMINALS),
            ("ordinals", ord_pipeline, CATEGORICAL_ORDINALS),
            ("booleans", bool_pipeline, BOOLEANS),
        ],
        remainder="drop",
    )


# Backwards-compatible default preprocessor instance
preprocessor = build_preprocessor()
