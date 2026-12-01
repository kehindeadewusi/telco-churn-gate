# %% [markdown]
# # Input Schema Validation
# Ensure that customer inputs meet the required feature schema before being processed by the prediction pipeline.

# %%

import pandas as pd
import pytest

from telco.core.cleaning import REQUIRED_FEATURES, validate_input


def test_validate_input_accepts_required_columns():
    """Accept an input containing the required feature schema."""
    customer = pd.DataFrame(columns=REQUIRED_FEATURES)

    validate_input(customer)


def test_validate_input_rejects_missing_columns():
    """Reject an input with missing required features."""
    customer = pd.DataFrame({"Age": [45]})

    with pytest.raises(ValueError, match="missing"):
        validate_input(customer)
