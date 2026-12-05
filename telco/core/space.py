"""Deploy the Gradio app in ``telco/space`` to a Hugging Face Space.

Creates the Space if needed, sets the variables ``app.py`` reads, and uploads the
app files. Re-running overwrites those variables and files.
"""
import os
from pathlib import Path

from huggingface_hub import HfApi

SPACE_DIR = Path(__file__).resolve().parents[1] / "space"
SPACE_FILES = ["app.py", "requirements.txt", "README.md", "sample_upload.csv"]


def deploy_space(
    repo_id: str,
    model_repo_id: str,
    model_revision: str = "main",
    private: bool = False,
    token: str | None = None,
):
    token = token or os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("Set HF_TOKEN to deploy to Hugging Face Spaces.")
    if not repo_id:
        raise RuntimeError("Pass in the Space REPO_ID to deploy to.")
    if not model_repo_id:
        raise RuntimeError("Pass in the model repo id the Space should serve.")

    api = HfApi(token=token)
    api.create_repo(
        repo_id,
        repo_type="space",
        space_sdk="gradio",
        exist_ok=True,
        private=private,
        space_hardware="zero-a10g",
    )

    variables = {
        "MODEL_SOURCE": "hf",
        "MODEL_REPO_ID": model_repo_id,
        "MODEL_REVISION": model_revision,
    }
    for key, value in variables.items():
        api.add_space_variable(repo_id, key, value)

    # Only needed for a private model repo. Deliberately separate from the deploy
    # token, so a write token is never stored in the Space.
    space_token = os.environ.get("SPACE_HF_TOKEN")
    if space_token:
        api.add_space_secret(repo_id, "HF_TOKEN", space_token)

    api.upload_folder(
        repo_id=repo_id,
        repo_type="space",
        folder_path=SPACE_DIR,
        allow_patterns=SPACE_FILES,
        commit_message="Deploy Gradio app",
    )
    print(f"Deployed to https://huggingface.co/spaces/{repo_id}")
