"""Centralized project path resolution.

Resolves data and output paths relative to the repository root so CLI commands,
scripts, notebooks, and tests work regardless of the current working directory.
Override the data directory via the ``TELCO_DATA_DIR`` environment variable.
"""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = Path(os.environ.get("TELCO_DATA_DIR", PROJECT_ROOT / "data"))
DEFAULT_OUT_DIR = DEFAULT_DATA_DIR / "out"
DEFAULT_MERGED_FILE = DEFAULT_OUT_DIR / "telco.xlsx"
DEFAULT_MODEL_FILE = DEFAULT_OUT_DIR / "telco_pipeline.pkl"
DEFAULT_METRICS_FILE = DEFAULT_OUT_DIR / "model_metrics.json"


def get_data_paths(data_dir: Path | str | None = None) -> dict[str, Path]:
    """Return resolved paths for raw inputs and pipeline outputs."""
    base = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    out = base / "out"
    return {
        "data_dir": base,
        "out_dir": out,
        "demographics": base / "Telco_customer_churn_demographics.xlsx",
        "services": base / "Telco_customer_churn_services.xlsx",
        "status": base / "Telco_customer_churn_status.xlsx",
        "locations": base / "Telco_customer_churn_location.xlsx",
        "population": base / "Telco_customer_churn_population.xlsx",
        "merged_file": out / "telco.xlsx",
        "model_file": out / "telco_pipeline.pkl",
        "metrics_file": out / "model_metrics.json",
    }
