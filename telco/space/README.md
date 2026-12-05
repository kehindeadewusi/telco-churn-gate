---
title: Telco Churn Classifier
sdk: gradio
sdk_version: 6.32.0
python_version: "3.12.12"
app_file: app.py
---

The app serves the Telco churn model. `MODEL_SOURCE` selects where it comes from.

| Variable | Default | Used when |
|---|---|---|
| `MODEL_SOURCE` | `local` | `local` or `hf` |
| `MODEL_REPO_ID` | none (required) | `hf` |
| `MODEL_REVISION` | `main` | `hf` |
| `MODEL_FILENAME` | `model.skops` | `hf` |
| `HF_TOKEN` | none | `hf`, private repos only |

Run with the local model (after `telco orchestrate` and `telco model`), from the
repository root:

```sh
uv run python telco/space/app.py
```

Run with a model from the Hugging Face Hub:

```sh
MODEL_SOURCE=hf MODEL_REPO_ID=<owner>/<repo> uv run python telco/space/app.py
```

## Predictions

- **Single customer:** fill in the form.
- **CSV upload:** one customer per row, then download the results with `Churn
  Prediction` and `Churn Probability` columns added. All required feature columns
  must be present and filled in; extra columns such as `Customer ID` are kept.
  The tab offers a five-customer sample for download
  ([sample_upload.csv](sample_upload.csv)).

## Deploy to a Space

```sh
HF_TOKEN=<write-token> telco deploy --repo-id <owner>/<space> --model-repo-id <owner>/<model>
```

This creates the Space if needed, uploads the app, and sets the `MODEL_SOURCE=hf`,
`MODEL_REPO_ID` and `MODEL_REVISION` variables. For a private model repo, also set
`SPACE_HF_TOKEN` to a read token; it is stored in the Space as the `HF_TOKEN` secret.

GitHub Actions runs this after publishing the model on pushes to `main`.
