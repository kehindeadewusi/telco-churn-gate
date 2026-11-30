# Telco Churn Gate

## Setup (once)

```bash
uv sync                     # build the project environment (.venv) from pyproject.toml
uv run pre-commit install   # activate auto-formatting / sync hooks once
code .
```

## How to work in this repo

Everything lives in plain `.py` files. Blocks separated by `# %%` markers run
cell-by-cell in VS Code — click ▶ "Run Cell" next to a block, exactly like a
Jupyter notebook. Run full scripts from the terminal with:

```bash
uv run python telco/scripts/orchestration.py # creates an intermediate file, see data/out
uv run python telco/scripts/modeling.py # creates a model, see data/out
uv run python telco/scripts/classify.py # a sample classification

uv run python telco/scripts/eda.py # EDA, with fg-data-profiling
```

## What each file/folder is for (jargon-free)

| Path | Role |
|---|---|
| `pyproject.toml` | The dependency recipe: which Python + which packages the project needs |
| `uv.lock` | Frozen copy of the recipe → everyone gets identical versions. Changed deps? run `uv sync` or `uv add <pkg>` again |
| `.venv/` | Where those packages actually got installed. Gitignored — never touch, never commit |
| `telco/scripts/` | Exploratory analysis code — commit it |
| `telco/core/` | Shared helpers (e.g. `utils.py`) |
| `telco/cli/` | Command-line entry point (`uv run telco`) |
| `notebooks/` | Your local scratch notebooks (`.ipynb`). Gitignored: the committed "notebook" is its `.py` twin in `telco/scripts/` |
| `jupytext.toml` | Keeps the `notebooks/*.ipynb` ↔ `telco/scripts/*.py` twins pointed at each other |
| `.pre-commit-config.yaml` | On every commit: auto-format code and sync twin notebooks |
| `tests/` | Automated tests |
| `data/`, `models/`, `reports/`, `figures/` | Gitignored outputs; big files never get committed |

## Commit etiquette

`git commit` triggers hooks automatically. If a hook fails, red output usually
says exactly what to fix (a lint error, an unformatted file, ...). You can run
all checks any time with:

```sh
uv run pre-commit run -a
```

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
  --help  Show this message and exit.

Commands:
  model        Make a model from the file generated in the orchestration...
  orchestrate  Read the raw source files, merge them and write the merged...
  run_all      Run the full pipeline in order: orchestrate, then model.
```

To run the full pipeline for example i.e. merge the files (orchestrate) and generate a model (model) at the same time:
```sh
telco run_all 
```

> TODO: Pass in the path to the Telco files so that they are not hardcoded in the repo.
