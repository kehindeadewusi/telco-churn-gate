"""Download the raw Telco source files from a Hugging Face dataset repo.

Used for local setup and by the training workflow on GitHub Actions. Files with
the same name in the data directory are overwritten.
"""

from pathlib import Path

from huggingface_hub import snapshot_download

from telco.core.paths import get_data_paths

# Keys of `get_data_paths` that name the raw inputs of `telco orchestrate`.
RAW_FILE_KEYS = ("demographics", "services", "status", "locations", "population")


def download_dataset(
    repo_id: str,
    data_dir: Path | str | None = None,
    token: str | None = None,
):
    """Download the raw files into ``data_dir`` and check none are missing.

    A token is only needed for a private repo; without one, ``HF_TOKEN`` or the
    saved Hugging Face login is used if present.
    """
    paths = get_data_paths(data_dir)
    raw_files = [paths[key] for key in RAW_FILE_KEYS]

    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=paths["data_dir"],
        allow_patterns=[path.name for path in raw_files],
        token=token or None,
    )

    missing = [path.name for path in raw_files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Not found in dataset {repo_id}: {', '.join(missing)}")
    print(f"Downloaded dataset from https://huggingface.co/datasets/{repo_id}")
