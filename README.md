# Telco Churn Gate

## Setup (once)

```bash
uv sync                     # build the project environment (.venv) from pyproject.toml
uv run pre-commit install   # activate auto-formatting / sync hooks once
code .
```

## How to work in this repo

Everything lives in plain `.py` files, however you can still prototype in Jupyter Notebooks by using Jupytext. 
See the [Jupytext](#jupytext) section below.

## Workflow

The project is automated and may be run from a terminal, which means it can be run on a CICD platform, local or cloud environment.

On a dev environment, you may `sync` to install the project, e.g.:

```sh
uv sync
```

Help running the command is available
```sh
telco --help  # or telco
```

The output shows the usage and available commands:

```sh
Usage: telco [OPTIONS] COMMAND [ARGS]...

  Telco churn pipeline.

Options:
  --data-dir PATH  Path to the directory containing the raw Telco Excel files.
  --help           Show this message and exit.

Commands:
  deploy       Deploy the Gradio app to a Hugging Face Space.
  download     Download the raw source files from a Hugging Face dataset...
  model        Train the churn model from the merged dataset and report...
  orchestrate  Read the raw source files, merge them and write the merged...
  publish      Publish the previously trained model to the Hugging Face Hub.
  run_all      Run the full pipeline in order: orchestrate, then model.
  shortlist    Benchmark candidate models via 5-fold Stratified CV on the...
```

The raw Excel files are not stored in this repo. Download them into `data/` first from a Hugging Face dataset repo (set HF_TOKEN if the dataset is private):
```sh
telco download --repo-id <dataset-repo-id>
```

To deploy the Gradio app to a Hugging Face Space (needs HF_TOKEN):
```sh
telco deploy --repo-id <space-id> --model-repo-id <model-repo-id>
```

To run the full pipeline for example i.e. merge the files (orchestrate) and generate a model (model) at the same time:
```sh
telco run_all
```

## What each file/folder is for (jargon-free)

| Path | Role |
|---|---|
| `pyproject.toml` | The dependency dependencies |
| `uv.lock` | Frozen copy of the recipe → everyone gets identical versions. Change dependencies with `uv add <pkg>` or `uv remove <pkg>`, and commit this file |
| `.python-version` | The Python version `uv` uses by default |
| `.venv/` | Where those packages actually got installed. Gitignored — never touch, never commit |
| `telco/core/` | The pipeline logic: dataset download, merging, cleaning, features, modeling, publishing, Space deployment, shared paths and helpers |
| `telco/cli/` | Command-line entry point (`uv run telco`) |
| `telco/scripts/` | Cell-style analysis scripts: EDA, orchestration, modeling, model selection, clustering and classification |
| `telco/space/` | The Gradio app deployed to Hugging Face Spaces, with its own `requirements.txt`, `README.md` and a sample upload CSV |
| `notebooks/` | Your local notebooks (`.ipynb`). Gitignored, apart from its `README.md`: the committed "notebook" is the `.py` twin in `telco/scripts/` |
| `jupytext.toml` | Keeps the `notebooks/*.ipynb` ↔ `telco/scripts/*.py` twins pointed at each other |
| `.pre-commit-config.yaml` | On every commit: tidy files, sync twin notebooks, lint and format code |
| `tests/` | Automated tests, plus the model quality gate (`check_quality.py`) and business evaluation (`business_quality.py`) |
| `.github/workflows/` | CI/CD: trains and validates the model, then publishes the model and Space from `main` |
| `REPORT.md` | Project report |
| `TODO.md` | Planned work and progress |
| `data/` | Raw Excel files fetched by `telco download`. Gitignored |
| `data/out/` | Pipeline outputs: merged dataset, trained model, metrics and quality reports. Gitignored |
| `reports/` | Created by `telco/scripts/model_selection.py` for experiment results and HTML reports. Gitignored |

## Commit etiquette

`git commit` triggers hooks automatically. If a hook fails, red output usually
says exactly what to fix (a lint error, an unformatted file, ...). You can run
all checks any time with:

```sh
uv run pre-commit run -a
```

## Jupytext
If you want the `.ipynb` of all `.py` in `telco/scripts/`, just run:

```sh
uv run jupytext --sync telco/scripts/*.py
```

If you want to generate the notebook for only one `.py` file, run:

```sh
uv run jupytext --sync telco/scripts/<name>.py
```

Similarly, if you work in notebooks, you can make the `.py` equivalent. For example, classify.ipynb

> The Pre-commit hook handles the sync automatically when setup.

```sh
uv run jupytext --sync notebooks/classify.ipynb
```
Will create the `telco/scripts/classify.py`

## Quality Assurance and CI/CD

The project implements automated testing and a model quality gate to ensure technical reliability, statistical performance and business relevance before deployment.

### Automated tests

| Component | Tests |
|---|---:|
| Input schema validation | 2 |
| Data quality | 7 |
| Preprocessing and feature engineering | 5 |
| Model artifact validation | 4 |
| Quality gate validation | 8 |
| **Total** | **26** |

Run all tests after generating the dataset and training the model:

```bash
uv run pytest tests/ -v
```

### Model acceptance criteria

| Metric | Minimum requirement |
|---|---:|
| Average Precision | 0.80 |
| Precision | 0.60 |
| Recall | 0.65 |
| Average Precision vs naive baseline | Above baseline |

These are project-specific acceptance criteria rather than universal machine learning standards. The thresholds reflect the retention objective and historical churn distribution, subject to business validation.

```bash
uv run python -m tests.check_quality
```

### Business evaluation

The operational model is compared against random selection and a business rule derived from the exploratory data analysis,
using the same campaign capacity of 300 customers.

```bash
uv run python -m tests.business_quality
```

The current model identifies 258 churners, compared with 212 using the business rule, representing a 21.7% improvement
at equal campaign capacity.

These results measure targeting efficiency, not actual customer retention or campaign profitability.

### Continuous Integration and Deployment

GitHub Actions validates data, preprocessing, model inference, statistical performance and artifact integrity before deployment.

Quality reports are preserved as workflow artifacts. Deployment to Hugging Face is restricted to successful runs on the main branch, triggered by a push or manually from the Actions tab.

## Presentation

Executive presentation (14 main slides + 15 annex slides, IBCS format) covering the business problem, EDA, model results, retention personas, hybrid campaign, and pilot plan, with live links to this repo and the Gradio demo (`https://tinyurl.com/telco-edsb26-g3`).
