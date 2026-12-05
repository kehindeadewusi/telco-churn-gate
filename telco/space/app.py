"""Gradio app serving the Telco churn model.

MODEL_SOURCE selects where the model comes from:

- local (default): the file written by ``telco model``.
- hf: downloaded from the Hugging Face Hub repo named by ``MODEL_REPO_ID``.
"""

import os
from pathlib import Path

import gradio as gr
import pandas as pd
import spaces
from huggingface_hub import hf_hub_download

from telco.core.cleaning import (
    BOOLEANS,
    CONTRACT_ORDER,
    NUMERICALS,
    REQUIRED_FEATURES,
    validate_input,
)
from telco.core.modeling import load_model
from telco.core.paths import DEFAULT_MODEL_FILE

MODEL_SOURCE = os.getenv("MODEL_SOURCE", "local").lower()
MODEL_REPO_ID = os.getenv("MODEL_REPO_ID")
MODEL_FILENAME = os.getenv("MODEL_FILENAME", DEFAULT_MODEL_FILE.name)
MODEL_REVISION = os.getenv("MODEL_REVISION", "main")  # Or a commit tag/SHA for production
HF_TOKEN = os.getenv("HF_TOKEN")  # Required only if the model repo is private

CHOICES = {
    "Gender": ["Female", "Male"],
    "Offer": ["None", "Offer A", "Offer B", "Offer C", "Offer D", "Offer E"],
    "Internet Type": ["None", "DSL", "Fiber Optic", "Cable"],
    "Payment Method": ["Bank Withdrawal", "Credit Card", "Mailed Check"],
    "Contract": CONTRACT_ORDER,
    **{name: ["No", "Yes"] for name in BOOLEANS},
}

# Initial form values: a realistic new fibre customer.
DEFAULTS = {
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
    **{name: "No" for name in BOOLEANS},
    "Phone Service": "Yes",
    "Internet Service": "Yes",
    "Streaming TV": "Yes",
    "Streaming Movies": "Yes",
    "Unlimited Data": "Yes",
    "Paperless Billing": "Yes",
}


def resolve_model_path() -> Path:
    """Return the local path of the model selected by `MODEL_SOURCE`."""
    if MODEL_SOURCE == "local":
        if not DEFAULT_MODEL_FILE.is_file():
            raise FileNotFoundError(
                f"{DEFAULT_MODEL_FILE} not found. Run `telco model` first."
            )
        return DEFAULT_MODEL_FILE
    if MODEL_SOURCE == "hf":
        if not MODEL_REPO_ID:
            raise RuntimeError("Set MODEL_REPO_ID when MODEL_SOURCE=hf.")
        return Path(
            hf_hub_download(
                repo_id=MODEL_REPO_ID,
                filename=MODEL_FILENAME,
                revision=MODEL_REVISION,
                token=HF_TOKEN,
            )
        )
    raise ValueError(f"MODEL_SOURCE must be 'local' or 'hf', got {MODEL_SOURCE!r}.")


# load_model trusts every type in the file: only point this at a repo you control.
model = load_model(resolve_model_path())
CLASSES = [str(c) for c in model.classes_]


# ZeroGPU Spaces refuse to start without this.
@spaces.GPU
def predict(*feature_values) -> tuple[str, dict[str, float]]:
    """Predict churn for one customer, given values in ``REQUIRED_FEATURES`` order."""
    row = pd.DataFrame([feature_values], columns=REQUIRED_FEATURES)
    if row.isna().any(axis=None):
        raise gr.Error("Please fill in every field.")
    validate_input(row)
    predicted_class = str(model.predict(row)[0])
    probabilities = model.predict_proba(row)[0]
    return predicted_class, {
        label: float(prob) for label, prob in zip(CLASSES, probabilities)
    }


def build_input(name: str):
    if name in NUMERICALS:
        return gr.Number(label=name, value=DEFAULTS[name])
    return gr.Dropdown(label=name, choices=CHOICES[name], value=DEFAULTS[name])


if MODEL_SOURCE == "hf":
    description = (
        f"Serving `{MODEL_FILENAME}` from "
        f"[`{MODEL_REPO_ID}`](https://huggingface.co/{MODEL_REPO_ID}) "
        f"@ `{MODEL_REVISION}`."
    )
else:
    description = f"Serving the locally trained `{DEFAULT_MODEL_FILE.name}`."

demo = gr.Interface(
    fn=predict,
    inputs=[build_input(name) for name in REQUIRED_FEATURES],
    outputs=[
        gr.Textbox(label="Churn Prediction"),
        gr.Label(label="Class Probabilities"),
    ],
    title="Telco Churn Classifier",
    description=description,
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
