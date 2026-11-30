"""Stage 2: Feature Engineering & Selection (TODO.md / Geron Step 4).

Provides a stateless scikit-learn transformer ``TelcoFeatureEngineer`` that runs
inside the modeling ``Pipeline`` (preventing train/test and train/serve skew)
plus permutation-importance utilities for feature selection.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, make_scorer

PROTECTION_SERVICES = [
    "Online Security",
    "Online Backup",
    "Device Protection Plan",
    "Premium Tech Support",
]

STREAMING_SERVICES = [
    "Streaming TV",
    "Streaming Movies",
    "Streaming Music",
]

ENGINEERED_NUMERICALS = [
    "protection_service_count",
    "streaming_service_count",
    "is_early_tenure",
    "avg_monthly_revenue",
    "charge_to_avg_ratio",
    "has_extra_data_charges",
    "has_refunds",
]


class TelcoFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add domain-driven features motivated by ``business_eda.py``.

    All transformations are row-wise and stateless so they can be safely placed
    inside a scikit-learn ``Pipeline`` without any data leakage.
    """

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        df["protection_service_count"] = (
            df[PROTECTION_SERVICES].eq("Yes").sum(axis=1).astype(float)
        )
        df["streaming_service_count"] = (
            df[STREAMING_SERVICES].eq("Yes").sum(axis=1).astype(float)
        )

        tenure = pd.to_numeric(df["Tenure in Months"], errors="coerce").fillna(0.0)
        safe_tenure = np.maximum(tenure, 1.0)

        total_revenue = pd.to_numeric(df["Total Revenue"], errors="coerce").fillna(0.0)
        total_charges = pd.to_numeric(df["Total Charges"], errors="coerce").fillna(0.0)
        monthly_charge = pd.to_numeric(df["Monthly Charge"], errors="coerce").fillna(
            0.0
        )
        extra_data = pd.to_numeric(
            df["Total Extra Data Charges"], errors="coerce"
        ).fillna(0.0)
        refunds = pd.to_numeric(df["Total Refunds"], errors="coerce").fillna(0.0)

        df["is_early_tenure"] = (tenure <= 6).astype(float)
        df["avg_monthly_revenue"] = total_revenue / safe_tenure

        avg_historical_charge = np.maximum(total_charges / safe_tenure, 1.0)
        df["charge_to_avg_ratio"] = monthly_charge / avg_historical_charge

        df["has_extra_data_charges"] = (extra_data > 0).astype(float)
        df["has_refunds"] = (refunds > 0).astype(float)

        return df


def compute_feature_importance(
    pipeline,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    n_repeats: int = 10,
    random_state: int = 42,
    pos_label: str = "Yes",
) -> pd.DataFrame:
    """Compute permutation importance on a validation split using PR-AUC."""
    scorer = make_scorer(
        average_precision_score,
        response_method="predict_proba",
        pos_label=pos_label,
    )
    result = permutation_importance(
        pipeline,
        X_val,
        y_val,
        scoring=scorer,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=-1,
    )
    return (
        pd.DataFrame(
            {
                "feature": X_val.columns,
                "importance_mean": result.importances_mean,
                "importance_std": result.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )
