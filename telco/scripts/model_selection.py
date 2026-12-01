# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.7
#   kernelspec:
#     display_name: edsb26-g3 (3.13.7)
#     language: python
#     name: python3
# ---

# %%
"""Model selection and evaluation: will a customer churn?

We split the customers into three sets, profile them, prepare the data with the
project's preprocessor, compare eight models in one table, choose on validation only
and score the winner on the test set once, at the end. Last, a report page shows what
the winner is worth to a retention team with limited capacity.

Functions defined here:
    add_rows: scores one fitted model on train and validation and logs the scores.
    score: computes the nine scores of a set of probabilities.
"""

# %% [markdown]
# # Telco churn: model selection and evaluation

# %% [markdown]
# ----------------------------------------------------------------------
# # STAGE 0. GET READY
# ----------------------------------------------------------------------

# %% [markdown]
# **0.1** Run `uv sync` once in the project folder, open this file in VS Code and check
# that the bar at the bottom shows the project's `.venv`.
#
# **0.2** The cell below prints the project folder, which every path in this file
# starts from, and checks Python, the `.venv`, the merged data file and four packages.
# You should see `True` three times and `OK` four times. If the data file is missing,
# run `uv run telco orchestrate` in the terminal first.

# %%
import sys
from importlib.util import find_spec

from telco.core.paths import DEFAULT_MERGED_FILE, PROJECT_ROOT

REPORTS = PROJECT_ROOT / "reports"
GENERATED = REPORTS / "generated"
print("Project folder :", PROJECT_ROOT)
print("Python 3.13    :", sys.version_info[:2] == (3, 13))
print("Running .venv  :", ".venv" in sys.executable)
print("Data in place  :", DEFAULT_MERGED_FILE.exists())
for package in ["pandas", "sklearn", "data_profiling", "plotly"]:
    print(f"{package:<15}:", "OK" if find_spec(package) else "MISSING")

# %% [markdown]
# ----------------------------------------------------------------------
# # STAGE 1. THREE SETS
# ----------------------------------------------------------------------
# The data is a single snapshot, one quarter (Q3), with no dates to split on, so the
# sets are drawn at random, stratified on the churn label. The test set is the same
# 20% that `telco.core.modeling.split_data` holds out for the deployed model. We
# profile it in step 1.3, but we choose nothing from it, and we score a model on it
# only once, at the end.

# %% [markdown]
# **1.1** We load the merged customers. `churn` is 1 when the customer left in the
# quarter.

# %%
from datetime import date

import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from telco.core import cleaning
from telco.core.modeling import RANDOM_STATE, split_data

df = pd.read_excel(DEFAULT_MERGED_FILE, keep_default_na=False, na_values=[""])
df["churn"] = (df[cleaning.TARGET] == "Yes").astype(int)
print("Customers, columns:", df.shape)

# %% [markdown]
# **1.2** The test set is the project's 20% hold-out. The remaining 80% is split again,
# stratified, into training (60% of all customers) and validation (20%).

# %%
SEED = RANDOM_STATE
FEATURES = cleaning.REQUIRED_FEATURES

dev, test = split_data(df)
train, val = train_test_split(
    dev, test_size=0.25, stratify=dev["churn"], random_state=SEED
)
y_train, y_val, y_test = train["churn"], val["churn"], test["churn"]

sets = []
for name, part in [("train", train), ("validation", val), ("test", test)]:
    sets.append(
        {
            "set": name if name != "test" else "test (kept for the end)",
            "customers": len(part),
            "share": len(part) / len(df),
            "churn_rate": part["churn"].mean(),
        }
    )
pd.DataFrame(sets).round(3)

# %% [markdown]
# **1.3** We profile the whole dataset and then each of the three sets, so we can
# compare them. This takes a minute or two and the cell prints nothing while it works.
# The four files go to `reports/generated/`: open them in your browser.

# %%
from data_profiling import ProfileReport

GENERATED.mkdir(parents=True, exist_ok=True)
for name, part in [("all", df), ("train", train), ("validation", val), ("test", test)]:
    rows = part[FEATURES + ["churn"]].copy()
    profile = ProfileReport(rows, title=f"Telco churn: {name}", progress_bar=False)
    profile.to_file(GENERATED / f"profile-churn-{name}.html")

# %% [markdown]
# **1.4** The project's preprocessor learns from the training rows only: the median
# and scale of each number, which categories exist, and the most frequent value to
# fill gaps. It then prepares any set the same way. The table shows what it does to
# each group of columns, and how many values are missing in training and validation.

# %%
preprocessor = cleaning.build_preprocessor().fit(train[FEATURES])
X_train = preprocessor.transform(train[FEATURES])
X_val = preprocessor.transform(val[FEATURES])

groups = [
    ("numbers", cleaning.NUMERICALS, "median fill, standardised"),
    ("nominal categories", cleaning.CATEGORICAL_NOMINALS, "'None' fill, one-hot"),
    ("Contract", cleaning.CATEGORICAL_ORDINALS, "ordered 0, 1, 2"),
    ("yes/no", cleaning.BOOLEANS, "0/1"),
    ("left out", cleaning.DROPPED_FEATURES, "dropped"),
]
pd.DataFrame(
    [
        {
            "group": group,
            "columns": len(cols),
            "treatment": treatment,
            "missing_in_train": int(train[cols].isna().sum().sum()),
            "missing_in_validation": int(val[cols].isna().sum().sum()),
        }
        for group, cols, treatment in groups
    ]
)

# %% [markdown]
# ----------------------------------------------------------------------
# # STAGE 2. EIGHT MODELS, ONE TABLE
# ----------------------------------------------------------------------
# Each cell below fits one model on the training rows and adds two rows to the table:
# its scores on the training rows and on the validation rows.
#
# The first five scores treat a customer as flagged when its probability is 0.5 or
# more. `accuracy` is the share of customers called right, and `balanced_accuracy`
# averages that share over the churners and the customers who stayed. `precision` is
# the share of flagged customers who churned, `recall` the share of churners we
# flagged, and `f1` combines the two. `roc_auc` and `pr_auc` use the probabilities
# themselves: how well the model ranks the churners above the others. A model that
# guesses gets 0.5 on `roc_auc` but the churn rate of the set on `pr_auc`. `log_loss`
# and `brier` measure how far the probabilities are from what happened, so for these
# two lower is better.
#
# With 26.5% churners, `pr_auc` is the score we choose on: it rewards ranking the
# churners first, which is what a retention team acts on.

# %%
today = date.today().isoformat()
columns = [
    "date",
    "model",
    "dataset",
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "pr_auc",
    "log_loss",
    "brier",
    "note",
]
results = pd.DataFrame(columns=columns)
fitted = {}


def score(y, p, threshold=0.5):
    """The nine scores of probabilities ``p`` against outcomes ``y``."""
    flagged = p >= threshold
    return [
        metrics.accuracy_score(y, flagged),
        metrics.balanced_accuracy_score(y, flagged),
        metrics.precision_score(y, flagged, zero_division=0),
        metrics.recall_score(y, flagged),
        metrics.f1_score(y, flagged, zero_division=0),
        metrics.roc_auc_score(y, p),
        metrics.average_precision_score(y, p),
        metrics.log_loss(y, p),
        metrics.brier_score_loss(y, p),
    ]


def add_rows(name, model, note=""):
    """Score a fitted model on train and validation and add both rows to the log."""
    fitted[name] = model
    for dataset, X, y in [("train", X_train, y_train), ("validation", X_val, y_val)]:
        p = model.predict_proba(X)[:, 1]
        results.loc[len(results)] = [today, name, dataset, *score(y, p), note]
    return results.round(3)


# %% [markdown]
# **2.1** The first rows: a model that does nothing and gives every customer the churn
# rate of the training rows. We read the other models against it: on `roc_auc` they
# all beat it, but on `accuracy` it is hard to beat, because it flags no customer and
# so is right on every customer who stayed.

# %%
add_rows(
    "Baseline (base rate)", DummyClassifier(strategy="prior").fit(X_train, y_train)
)

# %% [markdown]
# **2.2** A logistic regression.

# %%
add_rows("Logistic regression", LogisticRegression(max_iter=1000).fit(X_train, y_train))

# %% [markdown]
# **2.3** A decision tree limited to five levels, so it asks at most five questions
# about a customer.

# %%
add_rows(
    "Decision tree (depth 5)",
    DecisionTreeClassifier(max_depth=5, random_state=SEED).fit(X_train, y_train),
)

# %% [markdown]
# **2.4** A random forest: 100 trees, each grown on a different random sample of the
# training rows, with their answers averaged. This is the project's first model.

# %%
add_rows(
    "Random forest (100 trees)",
    RandomForestClassifier(n_estimators=100, random_state=SEED).fit(X_train, y_train),
)

# %% [markdown]
# **2.5** Histogram gradient boosting, which adds trees one after another, each one
# correcting what the earlier ones got wrong.

# %%
add_rows(
    "Histogram gradient boosting",
    HistGradientBoostingClassifier(random_state=SEED).fit(X_train, y_train),
)

# %% [markdown]
# **2.6** Classic gradient boosting, with its default settings: 100 shallow trees
# added one after another. The deployed model is this one with tuned settings; we
# leave those out here because they were tuned on all the non-test customers,
# validation rows included, which would flatter it in step 2.9.

# %%
add_rows(
    "Gradient boosting",
    GradientBoostingClassifier(random_state=SEED).fit(X_train, y_train),
)

# %% [markdown]
# **2.7** The next model gives each customer the churn rate of the 25 most similar
# customers in the training rows.

# %%
add_rows(
    "k-nearest neighbors (k=25)",
    KNeighborsClassifier(n_neighbors=25).fit(X_train, y_train),
)

# %% [markdown]
# **2.8** The same tree as in 2.3 with no depth limit: it keeps asking questions until
# it gets every training customer right. Compare its two rows with those of the
# depth-5 tree.

# %%
add_rows(
    "Decision tree (no depth limit)",
    DecisionTreeClassifier(max_depth=None, random_state=SEED).fit(X_train, y_train),
)

# %% [markdown]
# **2.9** We keep the validation rows, sort them by PR-AUC and take the top model as
# the winner. This is the only place where we choose. Two models with the same score to
# three decimals are a tie, not a winner, but the code still takes the top row. The
# table keeps every row ever added, so if you change a model, restart the kernel and
# run all cells before choosing here.

# %%
# The winner is chosen here, on validation only.
validation = results[results["dataset"] == "validation"]
validation = validation.sort_values("pr_auc", ascending=False)
best = validation["model"].iloc[0]
print("Winner:", best)
validation.round(3)

# %% [markdown]
# **2.10** The winner gives each customer a probability, and to act on it we need a
# threshold. Here are its precision and recall on validation at three thresholds.

# %%
p = fitted[best].predict_proba(X_val)[:, 1]
for threshold in [0.5, 0.4, 0.3]:
    flagged = p >= threshold
    precision = metrics.precision_score(y_val, flagged)
    recall = metrics.recall_score(y_val, flagged)
    print(
        f"{best}, threshold {threshold}:",
        f"precision {precision:.2f}, recall {recall:.2f}, flagged {flagged.mean():.1%}",
    )

# %% [markdown]
# **2.11 Campaign capacity, temporal sensitivity and financial exposure**
# Compare the same candidates at different contact capacities on validation,
# including a restricted feature set and observed monthly charge exposure.

# %%
import plotly.express as px
from sklearn.base import clone

CAPACITY_SCENARIOS = [0.05, 0.10, 0.20, 0.30]

# Keep the original models intact and fit a restricted preprocessor on train only.
excluded = {col for col in FEATURES if col.startswith("Total ")} | {
    "Tenure in Months",
    "Number of Referrals",
    "Referred a Friend",
    "Avg Monthly Long Distance Charges",
    "Avg Monthly GB Download",
}
restricted_features = [col for col in FEATURES if col not in excluded]
restricted_preprocessor = cleaning.build_preprocessor()
restricted_preprocessor.set_params(
    transformers=[
        (name, transformer, [col for col in cols if col not in excluded])
        for name, transformer, cols in restricted_preprocessor.transformers
    ]
)
X_train_restricted = restricted_preprocessor.fit_transform(train[restricted_features])
X_val_restricted = restricted_preprocessor.transform(val[restricted_features])

candidates = {
    name: model for name, model in fitted.items() if not name.startswith("Baseline")
}
restricted_models = {
    name: clone(model).fit(X_train_restricted, y_train)
    for name, model in candidates.items()
}
# Exposure is observed monthly charges of actual churners, not retention profit.
campaign_val = val.assign(exposure=val["Monthly Charge"] * val["churn"])
total_exposure = campaign_val["exposure"].sum()
total_churn = y_val.sum()
base_rate = y_val.mean()
business_rule = campaign_val.assign(
    contract_rank=campaign_val["Contract"].map(
        {name: i for i, name in enumerate(cleaning.CONTRACT_ORDER)}
    )
).sort_values(["contract_rank", "Tenure in Months", "Customer ID"])

campaign_rows = []
ap_rows = []
for track, models_in_track, X in [
    ("Main", candidates, X_val),
    ("Temporal Sensitivity", restricted_models, X_val_restricted),
]:
    rankings = {}
    for name, model in models_in_track.items():
        probabilities = model.predict_proba(X)[:, 1]
        rankings[name] = campaign_val.assign(probability=probabilities).sort_values(
            ["probability", "Customer ID"], ascending=[False, True]
        )
        ap_rows.append(
            {
                "Track": track,
                "Model": name,
                "Validation AP": metrics.average_precision_score(y_val, probabilities),
            }
        )
    rankings["Business rule"] = business_rule

    for share in CAPACITY_SCENARIOS:
        k = max(1, int(len(campaign_val) * share))
        rule_count = business_rule.head(k)["churn"].sum()
        outcomes = {
            name: (rank.head(k)["churn"].sum(), rank.head(k)["exposure"].sum())
            for name, rank in rankings.items()
        }
        outcomes["Random selection"] = (
            k * base_rate,
            k / len(campaign_val) * total_exposure,
        )
        for name, (count, exposure) in outcomes.items():
            campaign_rows.append(
                {
                    "Track": track,
                    "Model": name,
                    "Scenario": f"{share:.0%}",
                    "Contacts": k,
                    "Churners reached": count,
                    "Precision@K": count / k,
                    "Recall@K": count / total_churn,
                    "Lift@K": count / (k * base_rate),
                    "Gain vs rule": count - rule_count,
                    "Monthly Revenue Exposure": exposure,
                    "Revenue Capture": exposure / total_exposure,
                }
            )

campaign_results = pd.DataFrame(campaign_rows).sort_values(
    ["Track", "Contacts", "Precision@K"], ascending=[True, True, False]
)
temporal_ap = pd.DataFrame(ap_rows).pivot(
    index="Model", columns="Track", values="Validation AP"
)
temporal_ap["AP change (pp)"] = 100 * (
    temporal_ap["Temporal Sensitivity"] - temporal_ap["Main"]
)
temporal_ap = temporal_ap.sort_values("Main", ascending=False)

print("\nTemporal sensitivity: validation average precision")
print(temporal_ap.round(4).to_string())
print("\nCampaign capacity and financial exposure")
print(campaign_results.round(4).to_string(index=False))

GENERATED.mkdir(parents=True, exist_ok=True)
campaign_results.to_csv(REPORTS / "campaign-capacity.csv", index=False)
temporal_ap.to_csv(REPORTS / "campaign-temporal-ap.csv")

# Use the same model order and percentage scale for both feature tracks.
model_order = temporal_ap.index.tolist() + ["Business rule", "Random selection"]
for measure, message, filename in [
    ("Precision@K", "Customer targeting efficiency", "campaign-capacity.html"),
    (
        "Revenue Capture",
        "Observed monthly exposure captured",
        "campaign-financial.html",
    ),
]:
    fig = px.bar(
        campaign_results,
        x=measure,
        y="Model",
        color="Scenario",
        facet_col="Track",
        orientation="h",
        barmode="group",
        text_auto=".1%",
        category_orders={
            "Model": model_order,
            "Scenario": [f"{share:.0%}" for share in CAPACITY_SCENARIOS],
            "Track": ["Main", "Temporal Sensitivity"],
        },
        hover_data=[
            "Contacts",
            "Churners reached",
            "Recall@K",
            "Lift@K",
            "Monthly Revenue Exposure",
        ],
        title=f"<b>{message}</b><br>Telco customers | Validation set | Q3 snapshot",
        color_discrete_sequence=["#303030", "#606060", "#909090", "#b8b8b8"],
        template="simple_white",
    )
    fig.update_xaxes(tickformat=".0%", range=[0, 1.20], showgrid=False)
    fig.update_yaxes(autorange="reversed", title=None)
    fig.for_each_annotation(lambda a: a.update(text=a.text.replace("Track=", "")))
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_layout(height=1000, legend_title="Campaign capacity")
    fig.write_html(GENERATED / filename)
    fig.show()

# %% [markdown]
# ----------------------------------------------------------------------
# # STAGE 3. THE LOG, AND THE TEST SET ONCE
# ----------------------------------------------------------------------

# %% [markdown]
# **3.1** We save the table to `reports/experiments-churn.csv`. This file is our
# experiment log.

# %%
LOG = REPORTS / "experiments-churn.csv"
REPORTS.mkdir(exist_ok=True)
results.round(3).to_csv(LOG, index=False)
results.round(3)

# %% [markdown]
# **3.2** Now, and only now, we score the winner of step 2.9 on the test set. Its
# scores go into the log as one test row, and the file is saved again.

# %%
# best comes from step 2.9. Do not choose again here.
X_test = preprocessor.transform(test[FEATURES])
p_test = fitted[best].predict_proba(X_test)[:, 1]
results.loc[len(results)] = [
    today,
    best,
    "test",
    *score(y_test, p_test),
    "test opened once",
]
results.round(3).to_csv(LOG, index=False)
results.round(3)

# %% [markdown]
# The two charts below are for the development phase only: they look back at the
# models we compared and at how the winner did, and nothing is chosen from them. We
# still draw them by the [IBCS](https://www.ibcs.com/standards/) rules: the message
# first, then who, what and when; the three sets in gray, darker for the set used
# later; models are a structure, so they run down the page as bars; every bar carries
# its value instead of axes and grid lines; and all panels share one scale, from zero,
# except `log_loss`.

# %% [markdown]
# **3.3** The log as a chart, one panel per score, drawn here and saved as
# `reports/generated/churn-model-metrics.html`, which opens in any browser.

# %%
import plotly.graph_objects as go
from plotly.subplots import make_subplots

log = pd.read_csv(LOG)
panels = log.columns[3:-1]
gray = {"train": "#C0C0C0", "validation": "#808080", "test": "#404040"}
ranges = {panel: [0, 1.3] for panel in panels}
ranges["log_loss"] = [0, log["log_loss"].max() * 1.3]
names = {
    "accuracy": "Accuracy, threshold 0.5",
    "balanced_accuracy": "Balanced accuracy, threshold 0.5",
    "precision": "Precision, threshold 0.5",
    "recall": "Recall, threshold 0.5",
    "f1": "F1 score, threshold 0.5",
    "roc_auc": "ROC AUC",
    "pr_auc": "PR AUC (average precision)",
    "log_loss": "Log loss",
    "brier": "Brier score",
}
lower = ["log_loss", "brier"]
panel_titles = []
for panel in panels:
    better = "lower is better" if panel in lower else "higher is better"
    panel_titles.append(f"<b>{names[panel]}</b><br>{panel}, {better}")
fig = make_subplots(
    rows=3,
    cols=3,
    shared_yaxes=True,
    subplot_titles=panel_titles,
    horizontal_spacing=0.25,
    vertical_spacing=0.09,
)
for i, panel in enumerate(panels):
    row, col = i // 3 + 1, i % 3 + 1
    for dataset, color in gray.items():
        part = log[log["dataset"] == dataset]
        bar = go.Bar(
            x=part[panel],
            y=part["model"],
            name=dataset,
            orientation="h",
            marker_color=color,
            texttemplate="%{x:.3f}",
            textposition="outside",
            textfont_size=10,
            constraintext="none",
            cliponaxis=False,
            showlegend=i == 0,
        )
        fig.add_trace(bar, row=row, col=col)
    fig.update_xaxes(range=ranges[panel], row=row, col=col)
fig.update_xaxes(
    showticklabels=False, ticks="", showline=False, zeroline=True, zerolinecolor="black"
)
fig.update_yaxes(
    showticklabels=True,
    categoryorder="array",
    categoryarray=list(validation["model"]),
    autorange="reversed",
    ticks="",
    showline=False,
)
fig.update_annotations(font_size=12)
chosen = validation["pr_auc"].iloc[0]
tested = log.loc[log["dataset"] == "test", "pr_auc"].iloc[0]
title_lines = [
    (
        f"<b>{best} was chosen on validation (pr_auc {chosen:.3f})"
        f" and scores {tested:.3f} on test</b>"
    ),
    "Telco customers, churn models",
    (
        "<b>Nine scores</b> per model and set, sorted by validation pr_auc;"
        " log_loss on its own scale"
    ),
    (
        f"Q3 snapshot: train {len(train):,}, validation {len(val):,},"
        f" test {len(test):,} customers"
    ),
]
fig.update_layout(
    title={"text": "<br>".join(title_lines), "x": 0.01, "y": 0.98, "yanchor": "top"},
    template="simple_white",
    font={"family": "Arial", "size": 11, "color": "black"},
    legend={"orientation": "h", "x": 0, "y": 1.04, "yanchor": "bottom"},
    height=1100,
    margin={"t": 150, "b": 20},
)
fig.write_html(GENERATED / "churn-model-metrics.html")
fig.show()

# %% [markdown]
# **3.4** The precision-recall curve of the winner on each set: the share of flagged
# customers who churned (precision) against the share of churners caught (recall), at
# every threshold. The dotted line is random order, whose precision is the churn rate
# of the test set, and the area under each curve is close to the `pr_auc` of that row
# in the table. The chart is also saved as `reports/generated/churn-pr-curves.html`.

# %%
fig = go.Figure()
areas = {}
for dataset, X, y in [
    ("train", X_train, y_train),
    ("validation", X_val, y_val),
    ("test", X_test, y_test),
]:
    p = fitted[best].predict_proba(X)[:, 1]
    precision, recall, _ = metrics.precision_recall_curve(y, p)
    areas[dataset] = metrics.average_precision_score(y, p)
    line = {"color": gray[dataset], "width": 2}
    fig.add_trace(go.Scatter(x=recall, y=precision, name=dataset, line=line))
base_rate = y_test.mean()
fig.add_shape(
    type="line",
    x0=0,
    y0=base_rate,
    x1=1,
    y1=base_rate,
    line={"dash": "dot", "width": 1, "color": "gray"},
)
fig.add_annotation(
    x=1,
    y=base_rate,
    text=f"random order {base_rate:.3f}",
    showarrow=False,
    xanchor="right",
    yanchor="bottom",
    font={"size": 10, "color": "gray"},
)
fig.update_xaxes(range=[0, 1], constrain="domain", title="churners caught (recall)")
fig.update_yaxes(
    range=[0, 1.02],
    constrain="domain",
    scaleanchor="x",
    title="flagged customers who churned (precision)",
)
title_lines = [
    (
        f"<b>{best}: pr_auc {areas['train']:.3f} on train,"
        f" {areas['validation']:.3f} on validation, {areas['test']:.3f} on test</b>"
    ),
    "Telco customers, the churn model chosen in step 2.9",
    (
        "<b>Precision-recall curve</b>, flagged customers who churned against"
        " churners caught, at every threshold"
    ),
    (
        f"Q3 snapshot: train {len(train):,}, validation {len(val):,},"
        f" test {len(test):,} customers"
    ),
]
fig.update_layout(
    title={"text": "<br>".join(title_lines), "x": 0.01, "y": 0.98, "yanchor": "top"},
    template="simple_white",
    font={"family": "Arial", "size": 11, "color": "black"},
    legend={"x": 0.02, "xanchor": "left", "y": 0.02, "yanchor": "bottom"},
    width=760,
    height=800,
    margin={"t": 120},
)
fig.write_html(GENERATED / "churn-pr-curves.html")
fig.show()

# %% [markdown]
# ----------------------------------------------------------------------
# # STAGE 4. A REPORT PAGE FOR THE DECISION
# ----------------------------------------------------------------------
# A development chart helps choose a model; a report page helps a decision-maker act
# on it. The reader is a retention manager whose team can contact a limited number of
# customers. The decision: which customers to contact first. The question the page
# answers: with that capacity, how many churners does the model reach, against what
# the team could do without it?
#
# The page follows all the IBCS rules: a key message that can be checked against the
# bars, a three-line title (who, what with the measure in bold, when), the methods as
# bars down the page, the gap to the simple rule in its own column on the same scale,
# green for better and red for worse, values on the bars, and a footnote.

# %% [markdown]
# **4.1** Three ways to choose whom to contact in the test set, at the same capacity:
#
# - Model ranking: the customers with the highest churn probability from the winner.
# - Simple rule: month-to-month contracts first, shortest tenure first, a rule a team
#   could apply without a model.
# - Random order: the expected count at the test set's churn rate.
#
# `CAPACITY` is an assumption, about one customer in five of the test set: change it
# to the team's real number.

# %%
CAPACITY = 300

ranked = test.assign(p=p_test).sort_values("p", ascending=False)
contract_rank = test["Contract"].map(
    {name: i for i, name in enumerate(cleaning.CONTRACT_ORDER)}
)
rule = test.assign(contract_rank=contract_rank).sort_values(
    ["contract_rank", "Tenure in Months"]
)
reached = {
    "Model ranking": int(ranked["churn"].head(CAPACITY).sum()),
    "Simple rule": int(rule["churn"].head(CAPACITY).sum()),
    "Random order": round(CAPACITY * y_test.mean()),
}
page = pd.DataFrame({"AC": reached})
page["ΔRule"] = page["AC"] - reached["Simple rule"]
page.loc["Simple rule", "ΔRule"] = np.nan
page["share_of_churners"] = page["AC"] / y_test.sum()
page.round(3)

# %% [markdown]
# **4.2** The page, drawn here and saved as `reports/generated/churn-report-page.html`.
# Every number in the message is computed from the table above.

# %%
methods = list(page.index)
ac = page["AC"]
delta = page["ΔRule"]
gain = int(delta["Model ranking"])
scale = [0, ac.max() * 1.25]
fig = make_subplots(
    rows=1,
    cols=2,
    shared_yaxes=True,
    column_widths=[0.6, 0.4],
    horizontal_spacing=0.08,
    subplot_titles=["<b>AC</b>", "<b>ΔRule</b>"],
)
fig.add_trace(
    go.Bar(
        x=ac,
        y=methods,
        orientation="h",
        marker_color="#404040",
        text=[f"{v:,}" for v in ac],
        textposition="outside",
        cliponaxis=False,
        showlegend=False,
    ),
    row=1,
    col=1,
)
shown = delta.dropna()
fig.add_trace(
    go.Bar(
        x=shown,
        y=list(shown.index),
        orientation="h",
        marker_color=["#2E9E44" if v >= 0 else "#D7263D" for v in shown],
        text=[f"{v:+,.0f}".replace("-", "−") for v in shown],
        textposition="outside",
        cliponaxis=False,
        showlegend=False,
    ),
    row=1,
    col=2,
)
# Same unit, same scale: one customer has the same length in both columns.
span = scale[1] - scale[0]
low_delta = min(0, shown.min()) * 1.4
fig.update_xaxes(range=scale, row=1, col=1)
fig.update_xaxes(range=[low_delta, low_delta + span * 0.4 / 0.6], row=1, col=2)
fig.update_xaxes(
    showticklabels=False, ticks="", showline=False, zeroline=True, zerolinecolor="black"
)
fig.update_yaxes(
    categoryorder="array",
    categoryarray=methods,
    autorange="reversed",
    ticks="",
    showline=False,
)
title_lines = [
    (
        f"<b>Contacting the {CAPACITY} customers ranked highest by the model would reach"
        f" {ac['Model ranking']} churners, {gain} more than the simple rule</b>"
    ),
    "Telco customers, test set",
    f"<b>Churners reached</b> in #, among {CAPACITY} customers contacted, by method",
    "Q3 snapshot, AC, ΔRule",
]
footnote = (
    f"Capacity: {CAPACITY} customers, an assumption, to replace with the team's real"
    f" number. AC: customers who churned in Q3, test set only ({len(test):,} customers,"
    f" {y_test.sum()} churners).<br>Model: {best}, chosen on validation. Simple rule:"
    " month-to-month contracts first, then shortest tenure. Random order: expected"
    f" value at the test churn rate ({y_test.mean():.1%})."
)
fig.add_annotation(
    text=footnote,
    xref="paper",
    yref="paper",
    x=0,
    y=-0.18,
    showarrow=False,
    align="left",
    xanchor="left",
    yanchor="top",
    font={"size": 9, "color": "#404040"},
)
fig.update_layout(
    title={"text": "<br>".join(title_lines), "x": 0.01, "y": 0.97, "yanchor": "top"},
    template="simple_white",
    font={"family": "Arial", "size": 12, "color": "black"},
    width=900,
    height=460,
    margin={"t": 140, "b": 110, "l": 130},
)
fig.write_html(GENERATED / "churn-report-page.html")
fig.show()

# %% [markdown]
# **4.3** Below the page, the explanation and the decision. Check every number
# against the page before you use it.

# %%
lift = ac["Model ranking"] / ac["Random order"]
print(
    f"The model reaches {page.loc['Model ranking', 'share_of_churners']:.1%} of the"
    f" test set's churners with {CAPACITY / len(test):.1%} of its customers,"
    f" {lift:.1f} times what random order reaches."
)
print(
    f"The simple rule reaches {ac['Simple rule']}: contract and tenure already carry"
    " much of the signal, so it is a useful fallback."
)
print(
    "Limit: finding a likely churner is not keeping one; the page counts churners"
    " reached, not churners retained."
)
