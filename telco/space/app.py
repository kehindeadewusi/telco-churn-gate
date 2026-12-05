"""Gradio app serving the Telco churn model.

MODEL_SOURCE selects where the model comes from:

- local (default): the file written by ``telco model``.
- hf: downloaded from the Hugging Face Hub repo named by ``MODEL_REPO_ID``.
"""

import os
import tempfile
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
from telco.core.modeling import POS_LABEL, load_model
from telco.core.paths import DEFAULT_MODEL_FILE

MODEL_SOURCE = os.getenv("MODEL_SOURCE", "local").lower()
MODEL_REPO_ID = os.getenv("MODEL_REPO_ID")
MODEL_FILENAME = os.getenv("MODEL_FILENAME", DEFAULT_MODEL_FILE.name)
MODEL_REVISION = os.getenv(
    "MODEL_REVISION", "main"
)  # Or a commit tag/SHA for production
HF_TOKEN = os.getenv("HF_TOKEN")  # Required only if the model repo is private

# Offered for download on the CSV tab.
SAMPLE_CSV = Path(__file__).with_name("sample_upload.csv")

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


def read_customers(path: str) -> pd.DataFrame:
    """Read an uploaded CSV and check every required value is usable by the model."""
    try:
        # Keep the literal "None" used by Offer and Internet Type, as training does.
        df = pd.read_csv(
            path, keep_default_na=False, na_values=[""], encoding="utf-8-sig"
        )
        validate_input(df)
    except (ValueError, pd.errors.ParserError) as error:
        raise gr.Error(f"Could not use this CSV: {error}") from error
    if df.empty:
        raise gr.Error("The CSV has no data rows.")

    problems = []
    for name in REQUIRED_FEATURES:
        if name in NUMERICALS:
            numbers = pd.to_numeric(df[name], errors="coerce")
            invalid = numbers.isna()
            df[name] = numbers
            expected = "a number"
        else:
            invalid = ~df[name].isin(CHOICES[name])
            expected = f"one of {', '.join(CHOICES[name])}"
        if invalid.any():
            rows = ", ".join(str(i + 1) for i in invalid.to_numpy().nonzero()[0][:5])
            problems.append(f"{name} must be {expected} (data rows {rows})")
    if problems:
        raise gr.Error("Invalid values: " + "; ".join(problems[:5]))
    return df


def predict_csv(path: str | None) -> tuple[pd.DataFrame, str]:
    """Score every customer in a CSV; return the results and a downloadable copy."""
    if not path:
        raise gr.Error("Upload a CSV file first.")
    df = read_customers(path)
    features = df[REQUIRED_FEATURES]
    results = df.copy()
    results.insert(
        0,
        "Churn Probability",
        model.predict_proba(features)[:, CLASSES.index(POS_LABEL)].round(4),
    )
    results.insert(0, "Churn Prediction", model.predict(features))
    if "Customer ID" in results:
        results.insert(0, "Customer ID", results.pop("Customer ID"))

    # directory-per-request, avoids concurrency issues.
    output = Path(tempfile.mkdtemp()) / "churn_predictions.csv"
    results.to_csv(output, index=False)
    return results, str(output)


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

form_tab = gr.Interface(
    fn=predict,
    inputs=[build_input(name) for name in REQUIRED_FEATURES],
    outputs=[
        gr.Textbox(label="Churn Prediction"),
        gr.Label(label="Class Probabilities"),
    ],
    description=description,
    flagging_mode="never",
)

csv_tab = gr.Interface(
    fn=predict_csv,
    inputs=gr.File(label="Customer CSV", file_types=[".csv"], type="filepath"),
    outputs=[
        gr.Dataframe(label="Predictions", interactive=False),
        gr.File(label="Download predictions"),
    ],
    description=f"{description} Upload a CSV file using the attached sample.",
    flagging_mode="never",
)

with gr.Blocks() as csv_page:
    gr.DownloadButton("Download sample CSV (5 customers)", value=str(SAMPLE_CSV))
    csv_tab.render()

demo = gr.TabbedInterface(
    [form_tab, csv_page],
    ["Single customer", "CSV upload"],
    title="Telco Churn Classifier",
)

if __name__ == "__main__":
    demo.launch()
