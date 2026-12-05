import json
from pathlib import Path

import click
import pandas as pd

from telco.core.cleaning import TARGET
from telco.core.dataset import download_dataset
from telco.core.modeling import shortlist_models, split_data, train_model
from telco.core.orchestration import merge, read_file
from telco.core.paths import DEFAULT_DATA_DIR, get_data_paths
from telco.core.publish import push
from telco.core.space import deploy_space


def orchestrate(data_dir: Path | str | None = None):
    """Read the raw source files, merge them and write the merged dataset."""
    paths = get_data_paths(data_dir)
    demographics = read_file(paths["demographics"])
    services = read_file(paths["services"], keep_default_na=False)
    status = read_file(paths["status"])
    locations = read_file(paths["locations"])
    population = read_file(paths["population"])

    df = merge(
        demographics=demographics,
        services=services,
        status=status,
        locations=locations,
        population=population,
    )
    click.echo(df.head(3))
    paths["merged_file"].parent.mkdir(parents=True, exist_ok=True)
    df.to_excel(paths["merged_file"], index=False)
    click.echo(f"Wrote {paths['merged_file']}")


def shortlist(data_dir: Path | str | None = None):
    """Benchmark candidate models via 5-fold Stratified CV on the training split."""
    paths = get_data_paths(data_dir)
    if not paths["merged_file"].exists():
        raise click.ClickException(
            f"{paths['merged_file']} not found. Run `telco orchestrate` first."
        )
    df = pd.read_excel(paths["merged_file"], keep_default_na=False, na_values=[""])
    train_split, _ = split_data(df)
    X_train = train_split.drop(columns=[TARGET])
    y_train = train_split[TARGET]
    results = shortlist_models(X_train, y_train)
    click.echo(results.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


def model(data_dir: Path | str | None = None, tune: bool = True):
    """Train the churn model from the merged dataset and report held-out test metrics."""
    paths = get_data_paths(data_dir)
    if not paths["merged_file"].exists():
        raise click.ClickException(
            f"{paths['merged_file']} not found. Run `telco orchestrate` first."
        )
    _, _, metrics = train_model(
        input_path=paths["merged_file"],
        output_path=paths["model_file"],
        tune=tune,
    )
    click.echo(f"Wrote {paths['model_file']}")
    click.echo(
        f"Selected: {metrics['selected_model']} "
        f"(threshold={metrics['decision_threshold']:.3f})"
    )
    click.echo(
        f"Test Metrics -> PR-AUC: {metrics['pr_auc']:.4f} | "
        f"ROC-AUC: {metrics['roc_auc']:.4f} | "
        f"Recall: {metrics['recall']:.4f} | "
        f"Precision: {metrics['precision']:.4f} | "
        f"F1: {metrics['f1']:.4f}"
    )


def publish(
    data_dir: Path | str | None = None,
    repo_id: str | None = None,
    private: bool = False,
    token: str | None = None,
):
    """Publish the previously trained model to the Hugging Face Hub."""
    paths = get_data_paths(data_dir)
    for key in ("model_file", "metrics_file"):
        if not paths[key].exists():
            raise click.ClickException(
                f"{paths[key]} not found. Run `telco model` first."
            )
    metrics = json.loads(paths["metrics_file"].read_text(encoding="utf-8"))
    click.echo("Publishing model...")
    push(
        repo_id=repo_id,
        model_path=paths["model_file"],
        metrics=metrics,
        private=private,
        token=token,
    )
    click.echo("Done.")


def deploy(
    repo_id: str,
    model_repo_id: str,
    model_revision: str = "main",
    private: bool = False,
    token: str | None = None,
):
    """Deploy the Gradio app to a Hugging Face Space."""
    click.echo("Deploying Space...")
    deploy_space(
        repo_id=repo_id,
        model_repo_id=model_repo_id,
        model_revision=model_revision,
        private=private,
        token=token,
    )
    click.echo("Done.")


def download(
    repo_id: str,
    data_dir: Path | str | None = None,
    token: str | None = None,
):
    """Download the raw source files from a Hugging Face dataset repo."""
    download_dataset(repo_id=repo_id, data_dir=data_dir, token=token)


def run_all(data_dir: Path | str | None = None, tune: bool = True):
    """Run the full pipeline in order: orchestrate, then model."""
    orchestrate(data_dir=data_dir)
    model(data_dir=data_dir, tune=tune)


tune_option = click.option(
    "--tune/--no-tune",
    default=True,
    show_default=True,
    help="Tune and ensemble models; --no-tune runs a fast baseline.",
)


@click.group(help="Telco churn pipeline.")
@click.option(
    "--data-dir",
    type=click.Path(path_type=Path),
    default=DEFAULT_DATA_DIR,
    show_default=True,
    help="Path to the directory containing the raw Telco Excel files.",
)
@click.pass_context
def main(ctx: click.Context, data_dir: Path):
    ctx.ensure_object(dict)
    ctx.obj["data_dir"] = data_dir


@main.command("orchestrate", help=orchestrate.__doc__)
@click.pass_context
def orchestrate_cmd(ctx: click.Context):
    orchestrate(data_dir=ctx.obj["data_dir"])


@main.command("shortlist", help=shortlist.__doc__)
@click.pass_context
def shortlist_cmd(ctx: click.Context):
    shortlist(data_dir=ctx.obj["data_dir"])


@main.command("model", help=model.__doc__)
@tune_option
@click.pass_context
def model_cmd(ctx: click.Context, tune: bool):
    model(data_dir=ctx.obj["data_dir"], tune=tune)


@main.command("publish", help=publish.__doc__)
@click.option('--private', is_flag=True, help='Indicates a private HF repo.')
@click.option('--repo-id', required=True, help='Repo id e.g. edsb26_g3/telco.')
@click.option('--token', help='Hugging Face token (prefer the HF_TOKEN env variable; flags end up in shell history).')
@click.pass_context
def publish_cmd(ctx: click.Context, private: bool, repo_id: str, token: str | None = None):
    publish(data_dir=ctx.obj["data_dir"], repo_id=repo_id, private=private, token=token)


@main.command("deploy", help=deploy.__doc__)
@click.option('--private', is_flag=True, help='Create the Space as private (new Spaces only).')
@click.option('--repo-id', required=True, help='Space id e.g. edsb26_g3/telco-space.')
@click.option('--model-repo-id', required=True, help='Model repo the Space serves.')
@click.option('--model-revision', default='main', show_default=True, help='Model branch, tag or commit.')
@click.option('--token', help='Hugging Face token (prefer the HF_TOKEN env variable; flags end up in shell history).')
def deploy_cmd(private: bool, repo_id: str, model_repo_id: str, model_revision: str, token: str | None = None):
    deploy(repo_id=repo_id, model_repo_id=model_repo_id, model_revision=model_revision, private=private, token=token)


@main.command("download", help=download.__doc__)
@click.option('--repo-id', required=True, help='Dataset repo id e.g. edsb26_g3/telco-dataset.')
@click.option('--token', help='Hugging Face token (prefer the HF_TOKEN env variable; flags end up in shell history).')
@click.pass_context
def download_cmd(ctx: click.Context, repo_id: str, token: str | None = None):
    download(data_dir=ctx.obj["data_dir"], repo_id=repo_id, token=token)


@main.command("run_all", help=run_all.__doc__)
@tune_option
@click.pass_context
def run_all_cmd(ctx: click.Context, tune: bool):
    run_all(data_dir=ctx.obj["data_dir"], tune=tune)


if __name__ == "__main__":
    main()
