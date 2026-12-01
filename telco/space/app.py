import os
import gradio as gr
import numpy as np
from huggingface_hub import hf_hub_download
from skops.io import get_untrusted_types, load


MODEL_REPO_ID = os.getenv("MODEL_REPO_ID", "your-username/your-model-repo")
MODEL_FILENAME = os.getenv("MODEL_FILENAME", "model.skops")
MODEL_REVISION = os.getenv("MODEL_REVISION", "main")  # Pin to a git tag/SHA for production
HF_TOKEN = os.getenv("HF_TOKEN")  # Required only if the model repo is private


def get_model_from_hf(repo_id: str, filename: str, revision: str = "main", token: str = None):
    """Download and load a model from the Hugging Face Hub."""
    model_path = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        revision=revision,
        token=token,
    )
    unknown_types = get_untrusted_types(file=model_path)
    clf = load(model_path, trusted=unknown_types)
    return clf


def get_model_from_local(path: str):
    """Load a model from a local file."""
    # Inspect untrusted types inside the archive before loading
    unknown_types = get_untrusted_types(file=path)
    clf = load(path, trusted=unknown_types)
    return clf


# clf = get_model_from_hf(
#     repo_id=MODEL_REPO_ID,
#     filename=MODEL_FILENAME,
#     revision=MODEL_REVISION,
#     token=HF_TOKEN
# )
clf = get_model_from_local("../../data/out/model.skops")  # local testing.

# Extract class labels and expected feature count directly from the fitted model
CLASSES = [str(c) for c in getattr(clf, "classes_", ["Class 0", "Class 1"])]
N_FEATURES = getattr(clf, "n_features_in_", 4)
FEATURE_NAMES = list(
    getattr(clf, "feature_names_in_", [f"Feature {i + 1}" for i in range(N_FEATURES)])
)
print(f"Loaded model with {N_FEATURES} features: {FEATURE_NAMES} and classes: {CLASSES}")


def predict(*feature_values: float) -> tuple[str, dict[str, float]]:
    features = np.array([feature_values], dtype=float)
    predicted_class = str(clf.predict(features)[0])

    if hasattr(clf, "predict_proba"):
        probs = clf.predict_proba(features)[0]
        confidences = {label: float(prob) for label, prob in zip(CLASSES, probs)}
    else:
        confidences = {predicted_class: 1.0}

    return predicted_class, confidences


inputs = [gr.Number(label=name, value=0.0) for name in FEATURE_NAMES]

demo = gr.Interface(
    fn=predict,
    inputs=inputs,
    outputs=[
        gr.Textbox(label="Predicted Class"),
        gr.Label(label="Class Probabilities"),
    ],
    title="Telco Classifier",
    description=(
        f"Serving `{MODEL_FILENAME}` "
        f"([`{MODEL_REPO_ID}`](https://huggingface.co{MODEL_REPO_ID}) @ `{MODEL_REVISION}`)."
    ),
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()


# Inside your Gradio Space's app.py
# import joblib
# import gradio as gr
# from huggingface_hub import hf_hub_download

# # Download from the separate Model Repo (cached automatically by HF Spaces)
# model_path = hf_hub_download(
#     repo_id="your-org/my-rf-model",
#     filename="model.joblib",
#     revision="production",  # Or a specific tag/commit SHA
# )
# clf = joblib.load(model_path)

# def predict(f1, f2, f3, f4):
#     pred = clf.predict([[f1, f2, f3, f4]])[0]
#     return f"Predicted class: {pred}"

# demo = gr.Interface(fn=predict, inputs=["number"]*4, outputs="text")
# demo.launch()
