# %% [markdown]
# # Data Quality Tests
# Validate the integrity, completeness and consistency of the modeling dataset before training and deployment.
# %%

import pandas as pd
import pytest

from telco.core.cleaning import REQUIRED_FEATURES, TARGET
from telco.core.paths import DEFAULT_MERGED_FILE


@pytest.fixture(scope="module")
def data():
    """Load the merged dataset once for all data tests."""
    return pd.read_excel(
        DEFAULT_MERGED_FILE,
        keep_default_na=False,
        na_values=[""],
    )


def test_required_columns(data):
    """Ensure all modeling features and the target are available."""
    required = REQUIRED_FEATURES + [TARGET, "Customer ID"]
    assert set(required).issubset(data.columns)


def test_customer_ids(data):
    """Ensure one observation per identifiable customer."""
    assert data["Customer ID"].notna().all()
    assert data["Customer ID"].is_unique


def test_target_values(data):
    """Ensure both valid churn classes are present."""
    assert set(data[TARGET].unique()) == {"Yes", "No"}


def test_missing_values(data):
    """Check completeness of the current modeling dataset."""
    assert not data[REQUIRED_FEATURES].isna().any().any()


def test_numeric_ranges(data):
    """Reject invalid customer tenure, age and monthly charges."""
    assert data["Age"].between(0, 120).all()
    assert data["Tenure in Months"].ge(0).all()
    assert data["Monthly Charge"].ge(0).all()


def test_churn_distribution(data):
    """Detect major deviations from the historical churn rate."""
    churn_rate = data[TARGET].eq("Yes").mean()
    assert 0.20 <= churn_rate <= 0.40


def test_no_leakage_columns(data):
    """Ensure known post-churn variables are excluded."""
    forbidden = {
        "Churn Value",
        "Churn Score",
        "Churn Reason",
        "Churn Category",
        "Customer Status",
        "Satisfaction Score",
        "CLTV",
    }

    assert forbidden.isdisjoint(data.columns)
