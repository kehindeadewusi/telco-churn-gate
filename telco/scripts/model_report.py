# %%
"""Build a standalone Plotly report from saved Telco model experiments."""

# %% 00. Configuration
import argparse
from html import escape
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import precision_recall_curve, roc_curve

MODELS = ["Histogram Gradient Boosting", "Random Forest", "Logistic Regression"]
HGB = MODELS[0]
GRAY, BLUE, LIGHT = "#777777", "#34536b", "#c2c8ce"
COLORS = dict(zip(MODELS, [BLUE, GRAY, "#a18660"]))
METRICS = {
    "average_precision": "Average Precision",
    "roc_auc": "ROC-AUC",
    "accuracy": "Accuracy",
    "balanced_accuracy": "Balanced accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1",
    "log_loss": "Log loss",
    "brier_score": "Brier score",
}


def build_report(folder: Path) -> Path:
    """Read experiment exports only; never refit or evaluate the test set."""

    def read(name):
        path = folder / f"{name}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing experiment export: {path}")
        return pd.read_csv(path)

    cv = read("cross_validation_results")
    ablation = read("feature_ablation_results")
    tuning = read("tuning_summary")
    tuned = read("tuned_cv_results")
    nested = read("nested_cv_results")
    predictions = read("nested_oof_predictions")
    campaigns = read("nested_campaigns")
    thresholds = read("threshold_analysis")
    audit = read("leakage_audit")
    selection = read("nested_model_selection")

    nested = nested[nested["Model"].isin(MODELS)].copy()
    predictions = predictions[predictions["Model"].isin(MODELS)].copy()
    campaigns = campaigns[campaigns["Model"].isin(MODELS)].copy()
    if predictions.duplicated(["Model", "Track", "Customer ID"]).any():
        raise ValueError("Duplicate outer predictions for a model and track")
    main = nested[nested["Track"].eq("Main")]
    hgb = main[main["Model"].eq(HGB)]
    hgb_pred = predictions[
        predictions["Model"].eq(HGB) & predictions["Track"].eq("Main")
    ]
    population = hgb_pred["Customer ID"].nunique()
    prevalence = hgb_pred["Actual"].mean()
    parts = []
    figure_count = 0

    def heading(number, title, note):
        parts.append(
            f'<section id="s{number}"><h2>{number:02d} / {escape(title)}</h2><p>{escape(note)}</p>'
        )

    def end():
        parts.append("</section>")

    def table(frame):
        parts.append(
            '<div class="table-wrap">'
            + frame.to_html(
                index=False, float_format=lambda x: f"{x:,.4f}", escape=True
            )
            + "</div>"
        )

    def chart(fig, title, note="", height=420):
        nonlocal figure_count
        fig.update_layout(
            template="plotly_white",
            title=title,
            height=height,
            font={"family": "Arial, sans-serif", "size": 13},
            margin={"l": 45, "r": 35, "t": 75, "b": 55},
            legend={"orientation": "h", "y": -0.2},
            colorway=[BLUE, GRAY, "#a18660", LIGHT],
        )
        parts.append(
            '<div class="figure">'
            + fig.to_html(
                full_html=False,
                include_plotlyjs=(figure_count == 0),
                config={"displaylogo": False, "responsive": True},
            )
            + f'<p class="note">{escape(note)}</p></div>'
        )
        figure_count += 1

    # %% 01. Executive summary
    heading(
        1,
        "Executive summary",
        "Primary evidence: five outer folds of nested cross-validation. All results are retrospective; the reserved test set is not evaluated here.",
    )
    top = campaigns[
        (campaigns["Evaluation"] == "Nested CV")
        & (campaigns["Track"] == "Main")
        & (campaigns["Model"] == HGB)
        & (campaigns["Capacity (%)"] == 10)
    ].iloc[0]
    kpis = [
        ("Development customers", f"{population:,}"),
        ("Observed churn", f"{prevalence:.1%}"),
        ("HGB outer AP", f"{hgb['average_precision'].mean():.2%}"),
        ("HGB outer ROC-AUC", f"{hgb['roc_auc'].mean():.2%}"),
        ("Top 10% precision", f"{top['Precision']:.1%}"),
        ("Top 10% lift", f"{top['Lift']:.2f}x"),
    ]
    parts.append(
        '<div class="kpis">'
        + "".join(
            f"<div><small>{escape(k)}</small><strong>{escape(v)}</strong></div>"
            for k, v in kpis
        )
        + "</div>"
    )
    parts.append(
        "<p><strong>Decision:</strong> HGB is the leading retrospective candidate in the observed experiments. Future deployment requires point-in-time features, a later cohort and a retention pilot.</p>"
    )
    end()

    # %% 02. Exploratory model benchmarking
    heading(
        2,
        "Model benchmarking and overfitting",
        "Exploratory results on the Core feature set. Metrics are mean validation scores across five folds.",
    )
    means = cv[cv["Set"].eq("Validation")].groupby("Model")[list(METRICS)].mean()
    fig = go.Figure()
    buttons = []
    for i, (metric, label) in enumerate(METRICS.items()):
        ordered = means[metric].sort_values(
            ascending=metric not in {"log_loss", "brier_score"}
        )
        fig.add_bar(
            x=ordered.values,
            y=ordered.index,
            orientation="h",
            visible=i == 0,
            marker_color=[
                BLUE if n == ordered.index[-1] else LIGHT for n in ordered.index
            ],
            hovertemplate="%{y}: %{x:.4f}<extra></extra>",
        )
        buttons.append(
            {
                "label": label,
                "method": "update",
                "args": [
                    {"visible": [j == i for j in range(len(METRICS))]},
                    {"xaxis.title.text": label},
                ],
            }
        )
    fig.update_layout(
        showlegend=False,
        updatemenus=[{"buttons": buttons, "x": 1, "y": 1.16, "xanchor": "right"}],
        xaxis_title="Average Precision",
    )
    chart(
        fig,
        "Core model comparison — select metric",
        "Lower is better for log loss and Brier score; higher is better for other metrics.",
    )
    gaps = cv.groupby(["Model", "Set"], as_index=False)["average_precision"].mean()
    chart(
        px.bar(
            gaps,
            x="average_precision",
            y="Model",
            color="Set",
            barmode="group",
            orientation="h",
            color_discrete_map={"Train": LIGHT, "Validation": BLUE},
        ),
        "Training versus validation AP",
        "A large gap is a warning of overfitting, not proof of future failure.",
    )
    end()

    # %% 03. Feature selection
    heading(
        3,
        "Feature ablation and engineering",
        "Compare the same development folds across predefined feature sets; these are exploratory results.",
    )
    matrix = ablation[ablation["Set"].eq("Validation")].pivot_table(
        index="Model", columns="Feature Set", values="average_precision"
    )
    matrix = matrix.sort_values("A - Core", ascending=False).sort_index(axis=1)
    delta = (matrix.sub(matrix["A - Core"], axis=0)) * 100
    fig = go.Figure(
        go.Heatmap(
            z=delta.to_numpy(),
            x=delta.columns,
            y=delta.index,
            colorscale="RdBu",
            zmid=0,
            text=delta.round(2).to_numpy(),
            texttemplate="%{text:.2f}",
            colorbar_title="pp",
            hovertemplate="%{y}<br>%{x}<br>Delta: %{z:.2f} pp<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed")
    chart(
        fig,
        "AP change versus Core (percentage points)",
        "Financial ablation tests incremental predictive value, not causal price sensitivity.",
        530,
    )
    end()

    # %% 04. Hyperparameter optimization
    heading(
        4,
        "Hyperparameter optimization",
        "Grid search and re-evaluation use the same development folds; the next section mitigates this selection bias.",
    )
    tuning_plot = tuning.melt(
        id_vars=["Model", "Feature Set"],
        value_vars=["Original AP", "Tuned AP"],
        var_name="Stage",
        value_name="AP",
    )
    tuning_plot["Configuration"] = (
        tuning_plot["Model"] + " | " + tuning_plot["Feature Set"].str[0]
    )
    chart(
        px.bar(
            tuning_plot,
            x="AP",
            y="Configuration",
            color="Stage",
            barmode="group",
            orientation="h",
            color_discrete_map={"Original AP": LIGHT, "Tuned AP": BLUE},
        ),
        "Original versus tuned AP",
        "Same feature set for each before/after comparison.",
        470,
    )
    original_gap = ablation.pivot_table(
        index=["Model", "Feature Set"], columns="Set", values="average_precision"
    )
    optimized_gap = tuned.pivot_table(
        index=["Model", "Feature Set"], columns="Set", values="average_precision"
    )
    gap_table = (
        pd.concat(
            [
                (original_gap["Train"] - original_gap["Validation"]).rename("Original"),
                (optimized_gap["Train"] - optimized_gap["Validation"]).rename("Tuned"),
            ],
            axis=1,
        )
        .dropna()
        .mul(100)
        .reset_index()
    )
    gap_table["Configuration"] = (
        gap_table["Model"] + " | " + gap_table["Feature Set"].str[0]
    )
    chart(
        px.bar(
            gap_table.melt(
                id_vars="Configuration",
                value_vars=["Original", "Tuned"],
                var_name="Stage",
                value_name="AP gap (pp)",
            ),
            x="AP gap (pp)",
            y="Configuration",
            color="Stage",
            barmode="group",
            orientation="h",
            color_discrete_map={"Original": LIGHT, "Tuned": BLUE},
        ),
        "Train–validation gap on matched feature sets",
        "Isolates tuning from changes in feature selection.",
    )
    table(tuning[["Model", "Feature Set", "Best Parameters"]])
    end()

    # %% 05. Robust validation and leakage audit
    heading(
        5,
        "Robust validation and leakage audit",
        "Five outer folds and three inner folds. The restricted feature track is a sensitivity test, not temporal validation.",
    )
    nested_mean = nested.groupby(["Model", "Track"], as_index=False).agg(
        AP=("average_precision", "mean"),
        AP_SD=("average_precision", "std"),
        ROC_AUC=("roc_auc", "mean"),
        F1=("Optimized F1", "mean"),
        Precision=("Optimized Precision", "mean"),
        Recall=("Optimized Recall", "mean"),
        Brier=("brier_score", "mean"),
    )
    chart(
        px.bar(
            nested_mean,
            x="Model",
            y="AP",
            color="Track",
            barmode="group",
            error_y="AP_SD",
            color_discrete_map={"Main": BLUE, "Temporal": LIGHT},
        ),
        "Nested CV: main versus restricted features",
        "Error bars show outer-fold standard deviation, not confidence intervals.",
    )
    table(nested_mean)
    ref = tuning.assign(
        Track=tuning["Feature Set"].map(
            lambda x: "Temporal" if x.startswith("F -") else "Main"
        )
    )
    comparison = nested_mean.merge(
        ref[["Model", "Track", "Tuned AP"]],
        on=["Model", "Track"],
        validate="one_to_one",
    )
    comparison["Nested − exploratory (pp)"] = (
        comparison["AP"] - comparison["Tuned AP"]
    ) * 100
    table(comparison[["Model", "Track", "Tuned AP", "AP", "Nested − exploratory (pp)"]])
    counts = (
        nested.groupby(["Model", "Track", "Feature Set"])
        .size()
        .rename("Outer folds")
        .reset_index()
    )
    table(counts)
    table(
        selection.groupby(["Track", "Model"])
        .size()
        .rename("Inner selections")
        .reset_index()
    )
    for curve in ["PR", "ROC"]:
        fig = make_subplots(
            rows=1, cols=2, subplot_titles=["Main", "Restricted features"]
        )
        for col, track in enumerate(["Main", "Temporal"], 1):
            subset = predictions[
                (predictions["Model"] == HGB) & (predictions["Track"] == track)
            ]
            for fold, group in subset.groupby("Outer Fold"):
                if curve == "PR":
                    precision, recall, _ = precision_recall_curve(
                        group["Actual"], group["Probability"]
                    )
                    x, y = recall, precision
                else:
                    x, y, _ = roc_curve(group["Actual"], group["Probability"])
                fig.add_trace(
                    go.Scatter(
                        x=x,
                        y=y,
                        mode="lines",
                        name=f"Fold {fold}",
                        legendgroup=str(fold),
                        showlegend=col == 1,
                        line={
                            "color": px.colors.qualitative.Safe[(int(fold) - 1) % 11],
                            "width": 1.7,
                        },
                    ),
                    row=1,
                    col=col,
                )
            if curve == "PR":
                fig.add_hline(
                    y=subset["Actual"].mean(),
                    line_dash="dash",
                    line_color=GRAY,
                    row=1,
                    col=col,
                )
            else:
                fig.add_trace(
                    go.Scatter(
                        x=[0, 1],
                        y=[0, 1],
                        mode="lines",
                        line={"color": GRAY, "dash": "dash"},
                        showlegend=False,
                    ),
                    row=1,
                    col=col,
                )
            fig.update_xaxes(
                title_text="Recall" if curve == "PR" else "False positive rate",
                range=[0, 1],
                row=1,
                col=col,
            )
            fig.update_yaxes(
                title_text="Precision" if curve == "PR" else "True positive rate",
                range=[0, 1.02],
                row=1,
                col=col,
            )
        chart(
            fig,
            f"HGB outer-fold {curve} curves",
            "Each curve is evaluated within its own outer fold; no pooled probability ranking.",
        )
    fig = make_subplots(rows=1, cols=2, subplot_titles=["Main", "Restricted features"])
    for col, track in enumerate(["Main", "Temporal"], 1):
        sub = predictions[
            (predictions["Model"] == HGB) & (predictions["Track"] == track)
        ]
        cm = pd.crosstab(sub["Actual"], sub["Predicted"]).reindex(
            index=[0, 1], columns=[0, 1], fill_value=0
        )
        fig.add_trace(
            go.Heatmap(
                z=cm.values,
                x=["Stay", "Churn"],
                y=["Stay", "Churn"],
                text=cm.values,
                texttemplate="%{text}",
                colorscale="Blues",
                showscale=False,
                zmin=0,
                zmax=len(hgb_pred),
            ),
            row=1,
            col=col,
        )
        fig.update_xaxes(title_text="Predicted", row=1, col=col)
        fig.update_yaxes(title_text="Actual", autorange="reversed", row=1, col=col)
    chart(
        fig,
        "HGB confusion matrices at inner-selected thresholds",
        "Counts aggregate outer-fold decisions using thresholds selected separately within each inner loop.",
    )
    table(audit.fillna(""))
    parts.append(
        '<p class="note">Audit medians refer to exploratory risk groups. Excluding direct outcome fields and finding no duplicate profiles do not establish point-in-time availability. The initial EDA and candidate shortlist were informed by this dataset.</p>'
    )
    end()

    # %% 06. Business performance
    heading(
        6,
        "Business performance and retention strategy",
        "Campaign ranking is performed separately within each outer fold and then aggregated. Exposure is observed monthly charges among identified churners, not recovered revenue.",
    )
    business = campaigns[campaigns["Evaluation"].eq("Nested CV")].sort_values(
        "Capacity (%)"
    )
    for metric, title in [
        ("Recall", "Cumulative gains"),
        ("Lift", "Campaign lift"),
        ("Revenue Capture (%)", "Observed monthly exposure identified"),
    ]:
        fig = px.line(
            business,
            x="Capacity (%)",
            y=metric,
            color="Model",
            line_dash="Track",
            markers=True,
            color_discrete_map=COLORS,
        )
        if metric == "Recall":
            fig.add_trace(
                go.Scatter(
                    x=[0, 30],
                    y=[0, 0.30],
                    mode="lines",
                    line={"color": GRAY, "dash": "dot"},
                    name="Random selection (approx.)",
                )
            )
            fig.update_yaxes(tickformat=".0%")
        elif metric == "Lift":
            fig.add_hline(y=1, line_dash="dot", line_color=GRAY)
        else:
            fig.update_yaxes(ticksuffix="%")
        chart(
            fig,
            title,
            "Only the four evaluated capacity scenarios are shown; connecting lines are visual guides.",
        )
    show = business[business["Capacity (%)"].isin([10, 20])]
    table(
        show[
            [
                "Model",
                "Track",
                "Capacity (%)",
                "Contacts",
                "Churn Captured",
                "False Positives",
                "Precision",
                "Recall",
                "Lift",
                "Revenue Captured",
                "Revenue Capture (%)",
            ]
        ]
    )
    hgb_thresholds = thresholds[
        (thresholds["Model"] == HGB)
        & (thresholds["Feature Set"] == "D - Full Geography")
    ]
    chart(
        px.line(hgb_thresholds, x="Threshold", y=["Precision", "Recall", "F1"]),
        "Exploratory threshold trade-off — HGB",
        "This curve uses development OOF predictions after tuning. It is not an independent threshold performance estimate.",
    )
    parts.append(
        "<p><strong>Recommendation:</strong> prioritize a controlled retention pilot only after temporal validation. Capacity-based targeting, financial exposure and response to intervention are distinct objectives; neither churn classification nor monthly exposure estimates establish causal retention benefits.</p>"
    )
    end()

    # %% 07. Standalone HTML export
    css = """
    *{box-sizing:border-box}body{font:15px/1.55 Arial,sans-serif;color:#26333e;background:#edf0f3;margin:0}main{max-width:1220px;margin:auto;padding:28px}header,section{background:white;padding:25px;margin-bottom:18px;border:1px solid #d6dce1}header{border-top:5px solid #34536b}h1{font-size:30px;margin:0}h2{font-size:21px;border-bottom:1px solid #d6dce1;padding-bottom:10px}p{margin:8px 0 16px}.note,small{color:#5d6871;font-size:12px}.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px}.kpis div{padding:14px;background:#f3f5f7}.kpis strong{display:block;font-size:27px}.table-wrap{overflow:auto;margin:15px 0}table{border-collapse:collapse;width:100%;font-size:12px}th,td{text-align:right;padding:8px;border-bottom:1px solid #e0e4e8}th{background:#edf0f3}td:first-child,th:first-child{text-align:left}.figure{margin:16px 0;border-bottom:1px solid #e0e4e8}nav a{display:inline-block;margin:5px 15px 5px 0;color:#34536b}footer{font-size:12px;color:#5d6871}@media(max-width:600px){main{padding:8px}section,header{padding:12px}}
    """
    nav = "".join(f'<a href="#s{i}">{i:02d}</a>' for i in range(1, 7))
    html = f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Telco | Model comparison</title><style>{css}</style></head><body><main><header><small>EDSB · CUSTOMER RETENTION MANAGEMENT</small><h1>Telco Churn | Model Comparison</h1><p>Exploratory development, nested validation and campaign scenarios</p><nav>{nav}</nav></header>{"".join(parts)}<footer>Source: saved project experiment exports. No model fitting or reserved test-set evaluation is performed by this report.</footer></main></body></html>'
    output = folder / "model_comparison_report.html"
    output.write_text(html, encoding="utf-8")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results", type=Path, default=Path("data/out/model_comparison")
    )
    args = parser.parse_args()
    print(f"Report saved: {build_report(args.results).resolve()}")
