# %% [markdown]
# # Preprocessing and Feature Engineering Tests
# Verify that customer data is transformed consistently and safely during model training and inference.

# %%

import numpy as np
import pandas as pd

from telco.core.cleaning import build_preprocessor
from telco.core.features import TelcoFeatureEngineer


def test_preprocessor_output(sample_customers):
    """Ensure preprocessing produces finite numerical values."""
    transformed = build_preprocessor().fit_transform(sample_customers)

    assert transformed.shape[0] == len(sample_customers)
    assert np.isfinite(transformed).all()


def test_unknown_category(sample_customers):
    """Ensure unseen categories do not break inference."""
    preprocessor = build_preprocessor().fit(sample_customers)

    new_customer = sample_customers.iloc[[0]].copy()
    new_customer["Offer"] = "New Offer"

    transformed = preprocessor.transform(new_customer)

    assert np.isfinite(transformed).all()


def test_engineered_features(sample_customers):
    """Verify domain-driven feature calculations."""
    transformed = TelcoFeatureEngineer().fit_transform(sample_customers)

    assert transformed.iloc[0]["protection_service_count"] == 2
    assert transformed.iloc[0]["is_early_tenure"] == 1
    assert transformed.iloc[1]["is_early_tenure"] == 0
    assert transformed.iloc[0]["avg_monthly_revenue"] == 100
    assert transformed.iloc[0]["charge_to_avg_ratio"] == 1


def test_zero_tenure(sample_customers):
    """Prevent division by zero during feature engineering."""
    customer = sample_customers.iloc[[0]].copy()
    customer["Tenure in Months"] = 0

    transformed = TelcoFeatureEngineer().fit_transform(customer)

    assert np.isfinite(transformed["avg_monthly_revenue"]).all()


def test_original_data_unchanged(sample_customers):
    """Ensure feature engineering does not modify source data."""
    original = sample_customers.copy(deep=True)

    TelcoFeatureEngineer().fit_transform(sample_customers)

    pd.testing.assert_frame_equal(sample_customers, original)
