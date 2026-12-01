"""Save a scikit-learn model with skops, write a model card, and push both to the
Hugging Face Hub.

Re-running replaces the local files and overwrites model.skops and README.md
(the model card) in the Hub repo.
"""
import os
from pathlib import Path

import skops.io as sio
from huggingface_hub import HfApi, ModelCard
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from skops.card import Card

from telco.core.modeling import RANDOM_STATE, TARGET


OUT_DIR = Path("data/out")       # local folder mirrored to the Hub repo
DESCRIPTION = "Telecoms churn prediction model."

INTENDED_USES = (
    "Predicts whether a telecoms customer is likely to churn (`Churn Label` = Yes/No) "
    "from account, service, billing and demographic attributes. Intended for "
    "educational use and for prioritising retention outreach in a bootcamp project "
    "setting.\n\n"
    "Not intended for automated decisions that materially affect customers "
    "(e.g. denying service or changing prices) without human review."
)
LIMITATIONS = (
    "- Trained on a single static Telco customer dataset (~7,000 customers); it may not "
    "generalise to other operators, regions or time periods.\n"
    "- Quick baseline: no validation set, no hyperparameter tuning and no probability "
    "calibration.\n"
    "- Classes are imbalanced (~73% No / ~27% Yes), so accuracy alone flatters the model; "
    "see precision, recall and F1 for the churn class.\n"
    "- Uses demographic attributes (age, gender, location), which may encode bias. Review "
    "fairness before any real-world use.\n"
    "- Some features (e.g. total charges/revenue) accumulate over a customer's lifetime "
    "and may be partly derived from tenure."
)
TRAINING_PROCEDURE = (
    "- **Data:** merged Telco customer workbook (`data/out/telco.xlsx`), 41 columns, "
    f"target `{TARGET}`.\n"
    f"- **Split:** stratified 80/20 train/test split on the target, `random_state={RANDOM_STATE}`.\n"
    "- **Preprocessing:** scikit-learn `ColumnTransformer` (imputation and scaling for "
    "numeric columns, one-hot encoding for nominal columns, ordinal encoding for ordinal "
    "columns; remaining columns dropped), fitted as part of the pipeline.\n"
    f"- **Classifier:** `RandomForestClassifier(random_state={RANDOM_STATE})` with scikit-learn "
    "default hyperparameters (no tuning)."
)


def push(
    model,
    repo_id,
    test_split=None,
    private=False,
    token=None,
):
    token = token or os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("Set HF_TOKEN to push to the Hugging Face Hub.")
    if not repo_id:
        raise RuntimeError("Pass in the REPO_ID to publish to.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    model_path = OUT_DIR / "model.skops"
    sio.dump(model, model_path)

    # Model card (replaces any existing README.md)
    card = Card(model, model_format="skops")
    card.add(**{
        "Model description": DESCRIPTION,
        "Model description/Intended uses & limitations": f"### Intended uses\n\n{INTENDED_USES}\n\n### Limitations\n\n{LIMITATIONS}",
        "Model description/Training Procedure": TRAINING_PROCEDURE,
    })

    if test_split is not None:
        X_test, y_test = test_split.drop(TARGET, axis=1), test_split[TARGET].copy()
        pred = model.predict(X_test)
        card.add_metrics(
            **{
                "accuracy (test)": round(accuracy_score(y_test, pred), 4),
                "precision, churn (test)": round(precision_score(y_test, pred, pos_label="Yes"), 4),
                "recall, churn (test)": round(recall_score(y_test, pred, pos_label="Yes"), 4),
                "f1, churn (test)": round(f1_score(y_test, pred, pos_label="Yes"), 4),
            }
        )
    card.add(**{
        "How to Get Started with the Model": (
            "```python\n"
            "from huggingface_hub import hf_hub_download\n"
            "import skops.io as sio\n\n"
            f'path = hf_hub_download("{repo_id}", "model.skops")\n'
            "model = sio.load(path, trusted=sio.get_untrusted_types(file=path))\n"
            "```"
        )
    })

    hf_card = ModelCard(card.render())
    hf_card.data.library_name = "sklearn"
    hf_card.data.license = "mit"
    hf_card.data.tags = ["sklearn", "skops", "telco", "churn", "tabular-classification"]
    hf_card.save(OUT_DIR / "README.md")

    # Push both in one commit; files with the same name are overwritten
    api = HfApi(token=token)
    api.create_repo(repo_id, exist_ok=True, private=private)
    api.upload_folder(
        repo_id=repo_id,
        folder_path=OUT_DIR,
        # data/out also holds the merged customer dataset; never publish it
        allow_patterns=["model.skops", "README.md"],
        commit_message="Update model and model card",
    )
    print(f"Pushed to https://huggingface.co/{repo_id}")
