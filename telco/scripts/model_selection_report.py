"""Consolidate the Model experiment outputs without fitting or scoring models."""

import argparse
import json
from html import escape
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

METRICS = {
    "pr_auc": "Average precision (AP)",
    "roc_auc": "ROC-AUC",
    "accuracy": "Accuracy",
    "balanced_accuracy": "Balanced accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1 score",
    "log_loss": "Log loss",
    "brier": "Brier score",
}
LOWER = {"log_loss", "brier"}
COLORS = {"train": "#b8b8b8", "validation": "#45627b", "test": "#303030"}


def load_experiments(path: Path) -> pd.DataFrame:
    """Require the experiment log and a single held-out winner row, if present."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Obtain the saved experiment log first."
        )
    log = pd.read_csv(path)
    required = {"model", "dataset", *METRICS}
    if not required.issubset(log.columns):
        raise ValueError(f"Missing columns: {sorted(required - set(log.columns))}")
    if log.duplicated(["model", "dataset"]).any():
        raise ValueError("Duplicate model/set rows; use a single clean experiment run.")
    if not set(log["dataset"]).issubset(COLORS):
        raise ValueError("Unexpected dataset names in experiment log.")
    if log[list(METRICS)].isna().any().any():
        raise ValueError("Experiment metrics contain missing values.")
    if log["dataset"].eq("validation").sum() == 0:
        raise ValueError("No validation results in experiment log.")
    if log["dataset"].eq("test").sum() > 1:
        raise ValueError("Expected at most one held-out model row.")
    return log


def comparison_chart(log: pd.DataFrame) -> go.Figure:
    """Keep the validation ranking fixed and highlight the selected metric."""
    order = (
        log.loc[log["dataset"].eq("validation")]
        .sort_values("pr_auc", ascending=False)["model"]
        .tolist()
    )
    fig = go.Figure()
    for i, metric in enumerate(METRICS):
        for dataset, color in COLORS.items():
            part = log.loc[log["dataset"].eq(dataset)]
            fig.add_bar(
                x=part[metric],
                y=part["model"],
                orientation="h",
                name=dataset,
                marker_color=color,
                visible=i == 0,
                text=part[metric].round(3),
                textposition="outside",
                cliponaxis=False,
            )
    buttons = []
    for i, (metric, label) in enumerate(METRICS.items()):
        buttons.append(
            {
                "label": label,
                "method": "update",
                "args": [
                    {"visible": [j // 3 == i for j in range(len(METRICS) * 3)]},
                    {
                        "xaxis.title.text": label,
                        "xaxis.range": [0, max(1.0, log[metric].max()) * 1.16],
                    },
                ],
            }
        )
    fig.update_layout(
        template="plotly_white",
        barmode="group",
        height=560,
        title="Compare candidates using validation evidence",
        xaxis_title=METRICS["pr_auc"],
        xaxis_range=[0, 1.16],
        yaxis={
            "categoryorder": "array",
            "categoryarray": order,
            "autorange": "reversed",
        },
        margin={"l": 180, "r": 45, "t": 100, "b": 60},
        updatemenus=[{"buttons": buttons, "x": 1, "y": 1.17, "xanchor": "right"}],
        legend={"orientation": "h", "y": -0.16},
    )
    return fig


def gap_chart(log: pd.DataFrame) -> go.Figure:
    """Compare train and validation AP for the same fitted candidates."""
    wide = log.pivot(index="model", columns="dataset", values="pr_auc")
    wide = wide.dropna(subset=["train", "validation"]).copy()
    wide["gap"] = 100 * (wide["train"] - wide["validation"])
    wide = wide.sort_values("gap")
    fig = go.Figure(
        go.Bar(
            x=wide["gap"],
            y=wide.index,
            orientation="h",
            marker_color="#777777",
            text=[f"{v:+.1f}" for v in wide["gap"]],
            textposition="outside",
        )
    )
    fig.update_layout(
        template="plotly_white",
        height=400,
        title="Train minus validation AP (percentage points)",
        xaxis_title="Gap (pp)",
        margin={"l": 180, "r": 55},
    )
    return fig


def embed_chart(path: Path, height: int) -> str:
    """Reuse a saved Plotly document, without rerunning its evaluation."""
    if not path.is_file():
        return f'<p class="note">Not available: {escape(path.name)}. No values inferred.</p>'
    source = escape(path.read_text(encoding="utf-8"), quote=True)
    return (
        f'<iframe title="{escape(path.stem)}" sandbox="allow-scripts" '
        f'height="{height}" srcdoc="{source}"></iframe>'
    )


def table(frame: pd.DataFrame) -> str:
    return (
        '<div class="table">'
        + frame.to_html(index=False, escape=True, float_format=lambda x: f"{x:.3f}")
        + "</div>"
    )


def release_summary(path: Path) -> str:
    """Keep the deployment pipeline's metrics separate from the benchmark."""
    if not path.is_file():
        return '<p class="note">No model_metrics.json found. Deployment performance is not available.</p>'
    metrics = json.loads(path.read_text(encoding="utf-8"))
    keys = [
        "selected_model",
        "cv_pr_auc",
        "decision_threshold",
        "pr_auc",
        "roc_auc",
        "precision",
        "recall",
        "f1",
        "confusion_matrix",
    ]
    rows = [
        {"Measure": k, "Value": json.dumps(metrics[k], ensure_ascii=False)}
        for k in keys
        if k in metrics
    ]
    return table(pd.DataFrame(rows))


def build_report(root: Path) -> Path:
    reports = root / "reports"
    generated = reports / "generated"
    log = load_experiments(reports / "experiments-churn.csv")
    val = log.loc[log["dataset"].eq("validation")].sort_values(
        "pr_auc", ascending=False
    )
    test = log.loc[log["dataset"].eq("test")]
    winner = test.iloc[0]["model"] if len(test) else val.iloc[0]["model"]
    selected = val.loc[val["model"].eq(winner)]
    if selected.empty:
        raise ValueError("Held-out model is missing from validation log.")
    ap = selected.iloc[0]["pr_auc"]
    test_ap = f"{test.iloc[0]['pr_auc']:.3f}" if len(test) else "Not available"
    chart = comparison_chart(log).to_html(full_html=False, include_plotlyjs=False)
    gap = gap_chart(log).to_html(full_html=False, include_plotlyjs=False)
    pr = embed_chart(generated / "churn-pr-curves.html", 850)
    campaign = embed_chart(generated / "churn-report-page.html", 550)
    capacity_chart = embed_chart(generated / "campaign-capacity.html", 1050)
    financial_chart = embed_chart(generated / "campaign-financial.html", 1050)
    capacity_path = reports / "campaign-capacity.csv"
    temporal_path = reports / "campaign-temporal-ap.csv"
    capacity_table = '<p class="note">Updated campaign CSV not available.</p>'
    winners = '<p class="note">Scenario leaders not available.</p>'
    temporal_table = '<p class="note">Temporal AP comparison not available.</p>'
    if capacity_path.is_file():
        capacity = pd.read_csv(capacity_path)
        required = {
            "Track",
            "Model",
            "Scenario",
            "Contacts",
            "Precision@K",
            "Revenue Capture",
        }
        if required.issubset(capacity.columns) and set(capacity["Track"]) == {
            "Main",
            "Temporal Sensitivity",
        }:
            capacity_table = table(capacity)
            predictive = capacity.loc[
                ~capacity["Model"].isin(["Business rule", "Random selection"])
            ]
            leaders = []
            for (track, k), group in predictive.groupby(
                ["Track", "Contacts"], sort=True
            ):
                precision = group["Precision@K"].max()
                revenue = group["Revenue Capture"].max()
                leaders.append(
                    {
                        "Track": track,
                        "Capacity": group["Scenario"].iloc[0],
                        "Contacts": k,
                        "Best by precision": ", ".join(
                            group.loc[group["Precision@K"].eq(precision), "Model"]
                        ),
                        "Precision": f"{precision:.2%}",
                        "Best by exposure": ", ".join(
                            group.loc[group["Revenue Capture"].eq(revenue), "Model"]
                        ),
                        "Exposure captured": f"{revenue:.2%}",
                    }
                )
            winners = table(pd.DataFrame(leaders))
        else:
            capacity_table = '<p class="note">Legacy campaign results detected. Rerun the updated section 2.11.</p>'
    if temporal_path.is_file():
        temporal_table = table(pd.read_csv(temporal_path))
    release = release_summary(root / "data" / "out" / "model_metrics.json")
    scores = table(log.sort_values(["dataset", "pr_auc"], ascending=[True, False]))
    css = """
    *{box-sizing:border-box}body{margin:0;background:#f0f2f4;color:#252d35;font:15px/1.6 Arial,sans-serif}
    main{max-width:1180px;margin:auto;padding:24px}header,section{background:white;border:1px solid #d5dce1;padding:24px;margin-bottom:16px}
    header{border-top:5px solid #45627b}h1{font-size:30px;margin:6px 0}h2{font-size:22px;border-bottom:1px solid #d5dce1;padding-bottom:8px}
    .note,small,footer{font-size:13px;color:#596773}.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px}
    .kpis div{background:#f0f2f4;padding:15px}.kpis strong{display:block;font-size:23px}.table{overflow:auto}table{border-collapse:collapse;width:100%;font-size:12px}
    th,td{padding:8px;border-bottom:1px solid #dce1e5;text-align:right}th{background:#f0f2f4}th:first-child,td:first-child{text-align:left}
    iframe{width:100%;border:0}nav a{margin-right:15px;color:#45627b}summary{cursor:pointer;font-weight:bold}
    @media(max-width:600px){main{padding:8px}header,section{padding:12px}}
    """
    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Telco | Model v2 evidence review</title><style>{css}</style>
    <script>{get_plotlyjs()}</script></head><body><main>
    <header><small>EDSB · CUSTOMER RETENTION MANAGEMENT</small><h1>Model v2 | Evidence review</h1>
    <p>Separate the experimental benchmark from the deployable candidate and translate the evidence into a retention decision.</p>
    <nav><a href="#benchmark">Benchmark</a><a href="#risk">Robustness</a><a href="#business">Business</a><a href="#capacity">Campaign capacity</a><a href="#release">Release</a></nav></header>
    <section><h2>01 / Executive summary</h2><div class="kpis">
    <div><small>Benchmark winner (logged test row, if present)</small><strong>{escape(str(winner))}</strong></div>
    <div><small>Validation AP (rounded log)</small><strong>{ap:.3f}</strong></div>
    <div><small>Held-out AP (rounded log)</small><strong>{test_ap}</strong></div>
    <div><small>Benchmark candidates</small><strong>{len(val)}</strong></div></div>
    <p class="note">The benchmark uses a 60/20/20 split. The operational training pipeline uses development CV and may select a different model. Do not select or retune using held-out scores. The original dataset is a single historical snapshot.</p></section>
    <section id="benchmark"><h2>02 / Model benchmarking</h2>{chart}
    <p class="note">Higher is better except log loss and Brier score. Missing test bars mean those models were not evaluated on the reserved set. The CSV stores rounded values; ties may be indistinguishable.</p>
    <details><summary>Full experiment log</summary>{scores}</details></section>
    <section id="risk"><h2>03 / Generalization and ranking</h2>{gap}{pr}
    <p class="note">Train-validation gap is a warning, not a proof of future failure. No temporal validation is possible without dated observations; a retrospective test does not establish prospective performance.</p></section>
    <section id="business"><h2>04 / Does ML beat a simple retention rule?</h2>{campaign}
    <p>Compare the model with month-to-month contracts first, shortest tenure first, and random selection at the same capacity. A useful model should justify its added complexity. Churners reached are not churners saved; an intervention trial is required.</p></section>
    <section id="capacity"><h2>05 / Campaign capacity analysis</h2>
    <p>Compare the same seven candidate algorithms at 5%, 10%, 20% and 30% contact capacity on validation. Main uses the existing models; Temporal Sensitivity refits clones with cumulative totals, tenure, referrals and selected usage averages removed. Both use the same train and validation split.</p>
    <h3>Temporal sensitivity — average precision</h3>{temporal_table}
    <p class="note">A negative AP change indicates a decline after removing features. This is a feature-availability sensitivity analysis, not a time-based validation.</p>
    <h3>Best predictive model by campaign objective</h3>{winners}
    <p class="note">Leaders are descriptive validation results, not a new deployment decision. Exact ties are listed together.</p>
    <h3>Customer targeting</h3>{capacity_chart}
    <h3>Financial targeting</h3>{financial_chart}
    <p>Financial exposure equals the sum of observed monthly charges for actual churners within the contacted group. Revenue capture is that sum divided by all validation churners' monthly charges. The ranking still uses churn probability; it is not optimized for revenue. Random selection shows expected values. The same business-rule reference uses tenure even in the restricted comparison, so it assumes tenure is available.</p>
    <details><summary>Full campaign capacity results (rates shown as fractions)</summary>{capacity_table}</details>
    <p class="note">These exploratory validation results are separate from the operational model and the held-out test evaluation. A single historical snapshot cannot establish temporal availability or future performance. Monthly charges are not profit, retained revenue or causal campaign benefit.</p></section>
    <section id="release"><h2>06 / Operational model and quality gate readiness</h2>{release}
    <p class="note">These are the separately saved operational pipeline metrics, if available. They are not necessarily from the benchmark winner above. The release gate must test the actual serialized artifact, use agreed thresholds and record provenance. This report does not approve any deployment.</p></section>
    <footer>Source: existing Model v2 experiment log, generated charts, optional campaign-capacity.csv, campaign-temporal-ap.csv, campaign-financial.html and model_metrics.json. No fitting or additional test evaluation performed.</footer></main></body></html>"""
    generated.mkdir(parents=True, exist_ok=True)
    output = generated / "model_selection_report.html"
    output.write_text(html, encoding="utf-8")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    print(f"Report saved: {build_report(args.root).resolve()}")
