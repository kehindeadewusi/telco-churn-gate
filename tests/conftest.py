# %% [markdown]
# # Shared Test Fixtures
# Provide reusable synthetic customer data for testing preprocessing, feature engineering and model inference.
# %%

import pandas as pd
import pytest

from telco.core.cleaning import BOOLEANS, NUMERICALS


@pytest.fixture
def sample_customers():
    """Create two synthetic customers with valid features."""
    customer = {
        **{col: 0.0 for col in NUMERICALS},
        **{col: "No" for col in BOOLEANS},
        "Age": 45,
        "Gender": "Female",
        "Offer": "None",
        "Internet Type": "Fiber Optic",
        "Payment Method": "Bank Withdrawal",
        "Contract": "Month-to-Month",
        "Tenure in Months": 4,
        "Monthly Charge": 80.0,
        "Total Charges": 320.0,
        "Total Revenue": 400.0,
        "Internet Service": "Yes",
        "Online Security": "Yes",
        "Premium Tech Support": "Yes",
    }

    second_customer = {
        **customer,
        "Tenure in Months": 24,
        "Contract": "Two Year",
        "Offer": "Offer A",
    }

    return pd.DataFrame([customer, second_customer])
