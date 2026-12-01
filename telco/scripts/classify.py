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
# # Classify
#
# A notebook/script to test the saved Telco churn model pipeline on a realistic
# single-customer input row.
#
# ```Note:``` Gradio (or FastAPI) will validate inputs against
# `telco.core.cleaning.validate_input` using the same full feature schema.
#
# ## Steps:
# 1. `uv run telco orchestrate`
# 2. `uv run telco model`
# 3. `uv run python telco/scripts/classify.py`

# %%
import joblib
import pandas as pd

from telco.core.cleaning import validate_input
from telco.core.modeling import POS_LABEL
from telco.core.paths import DEFAULT_MODEL_FILE

# %%
model_pipeline = joblib.load(DEFAULT_MODEL_FILE)

# %%
# Realistic California telco customer row containing all REQUIRED_FEATURES
sample_customer = {
    "Age": 45,
    "Number of Dependents": 1,
    "Number of Referrals": 0,
    "Tenure in Months": 4,
    "Avg Monthly Long Distance Charges": 18.50,
    "Avg Monthly GB Download": 28,
    "Monthly Charge": 89.95,
    "Total Charges": 359.80,
    "Total Refunds": 0.0,
    "Total Extra Data Charges": 0,
    "Total Long Distance Charges": 74.00,
    "Total Revenue": 433.80,
    "Latitude": 32.7157,
    "Longitude": -117.1611,
    "Population": 42500,
    "Gender": "Female",
    "Offer": "None",
    "Internet Type": "Fiber Optic",
    "Payment Method": "Bank Withdrawal",
    "Contract": "Month-to-Month",
    "Married": "No",
    "Phone Service": "Yes",
    "Multiple Lines": "No",
    "Internet Service": "Yes",
    "Online Security": "No",
    "Online Backup": "No",
    "Device Protection Plan": "No",
    "Premium Tech Support": "No",
    "Streaming TV": "Yes",
    "Streaming Movies": "Yes",
    "Streaming Music": "No",
    "Unlimited Data": "Yes",
    "Paperless Billing": "Yes",
}

input_df = pd.DataFrame([sample_customer])
validate_input(input_df)

predictions = model_pipeline.predict(input_df)
print(f"Classified Label: {predictions[0]}")

# %%
probabilities = model_pipeline.predict_proba(input_df)
pos_idx = list(model_pipeline.classes_).index(POS_LABEL)
print(f"Probability of Churn ({POS_LABEL}): {probabilities[0][pos_idx] * 100:.2f}%")
