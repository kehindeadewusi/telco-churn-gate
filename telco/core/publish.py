"""Write a model card for a trained skops model and push both to the Hugging Face
Hub.

The model file is uploaded exactly as saved by training. Re-running replaces the
local README.md and overwrites model.skops and README.md in the Hub repo.
"""
import os
from pathlib import Path

from huggingface_hub import HfApi, ModelCard
from skops.card import Card

from telco.core.modeling import CV_SPLITS, RANDOM_STATE, TARGET, load_model

SOURCE_URL = "https://github.com/kehindeadewusi/telco-churn-gate"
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
    "- Metrics come from a single held-out test split, so they carry sampling "
    "uncertainty.\n"
    "- Probabilities are not separately calibrated; do not read them as exact churn "
    "likelihoods.\n"
    "- Classes are imbalanced (~73% No / ~27% Yes), so accuracy alone flatters the model; "
    "see precision, recall and F1 for the churn class.\n"
    "- Uses demographic attributes (age, gender, location), which may encode bias. Review "
    "fairness before any real-world use.\n"
    "- Some features (e.g. total charges/revenue) accumulate over a customer's lifetime "
    "and may be partly derived from tenure."
)


def training_procedure(metrics: dict) -> str:
    """Describe how the published model was trained, based on its saved metrics."""
    if metrics["cv_pr_auc"] is None:
        selection = (
            "- **Classifier:** `HistGradientBoostingClassifier` with balanced class "
            "weights and otherwise default hyperparameters (no tuning).\n"
            f"- **Decision threshold:** {metrics['decision_threshold']:.3f} (default)."
        )
    else:
        selection = (
            f"- **Model selection:** candidates shortlisted with {CV_SPLITS}-fold "
            "stratified CV; the top ones tuned by randomized search on PR-AUC and "
            "compared with a soft-voting ensemble.\n"
            f"- **Selected model:** `{metrics['selected_model']}` "
            f"(CV PR-AUC {metrics['cv_pr_auc']:.4f}).\n"
            f"- **Decision threshold:** {metrics['decision_threshold']:.3f}, tuned "
            "for F1 with cross-validation on the training split."
        )
    return (
        f"- **Data:** merged Telco customer dataset, target `{TARGET}`.\n"
        "- **Split:** stratified 80/20 train/test split on the target, "
        f"`random_state={RANDOM_STATE}`.\n"
        "- **Preprocessing:** feature engineering followed by a scikit-learn "
        "`ColumnTransformer` (imputation and scaling for numeric columns, one-hot "
        "encoding for nominal columns, ordinal encoding for ordinal and yes/no "
        "columns; remaining columns dropped), fitted as part of the pipeline.\n"
        + selection
    )


def push(
    repo_id: str,
    model_path: Path | str,
    metrics: dict,
    private: bool = False,
    token: str | None = None,
):
    token = token or os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("Set HF_TOKEN to push to the Hugging Face Hub.")
    if not repo_id:
        raise RuntimeError("Pass in the REPO_ID to publish to.")

    model_path = Path(model_path)
    out_dir = model_path.parent

    # Model card (replaces any existing README.md)
    card = Card(load_model(model_path), model_format="skops")
    card.add(**{
        "Model description": DESCRIPTION,
        "Model description/Intended uses & limitations": f"### Intended uses\n\n{INTENDED_USES}\n\n### Limitations\n\n{LIMITATIONS}",
        "Model description/Training Procedure": training_procedure(metrics),
    })
    card.add_metrics(**metrics)
    card.add(**{
        "How to Get Started with the Model": (
            "The pipeline uses custom transformers from the `telco` package, so "
            "install it first:\n\n"
            "```bash\n"
            f"pip install git+{SOURCE_URL}\n"
            "```\n\n"
            "```python\n"
            "from huggingface_hub import hf_hub_download\n"
            "import skops.io as sio\n\n"
            f'path = hf_hub_download("{repo_id}", "{model_path.name}")\n'
            "untrusted = sio.get_untrusted_types(file=path)\n"
            "print(untrusted)  # review these types before trusting them\n"
            "model = sio.load(path, trusted=untrusted)\n"
            "```"
        )
    })

    hf_card = ModelCard(card.render())
    hf_card.data.library_name = "sklearn"
    hf_card.data.license = "mit"
    hf_card.data.tags = ["sklearn", "skops", "telco", "churn", "tabular-classification"]
    hf_card.save(out_dir / "README.md")

    # Push both in one commit; files with the same name are overwritten
    api = HfApi(token=token)
    api.create_repo(repo_id, exist_ok=True, private=private)
    api.upload_folder(
        repo_id=repo_id,
        folder_path=out_dir,
        allow_patterns=[model_path.name, "README.md"],
        commit_message="Update model and model card",
    )
    print(f"Pushed to https://huggingface.co/{repo_id}")
