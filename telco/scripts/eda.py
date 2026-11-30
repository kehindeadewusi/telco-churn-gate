# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: edsb26-g3 (3.13.7)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Exploratory Data Analysis
#
# A quick data profile using `fg-data-profiling`, formerly `y-data-profiling`.
#
# Note: We profile **only the 80% training split** (using the exact same
# stratified `split_data` helper as `telco/core/modeling.py`) to avoid test-set
# leakage.

# %%
import matplotlib.pyplot as plt
import pandas as pd
from data_profiling import ProfileReport

from telco.core.modeling import split_data
from telco.core.paths import DEFAULT_MERGED_FILE, DEFAULT_OUT_DIR


def explore(df: pd.DataFrame, output=DEFAULT_OUT_DIR / "report.html"):
    profile = ProfileReport(df, title="Profiling Report (Training Split Only)")
    profile.to_file(output)
    profile.to_notebook_iframe()


# %%
df = pd.read_excel(DEFAULT_MERGED_FILE, keep_default_na=False, na_values=[""])
train_split, _ = split_data(df)
print(f"Profiling training split only: {len(train_split)} of {len(df)} rows")
explore(df=train_split)

# %% [markdown]
# ## Hypothesis Generation
#
# ### TODO:
#
# 1. Data profiling highlights
# 1. Outline the relationships between the features and targets

# %%
# cool = retained, warm = churned (plotted on training split only)
churn_colors = {"No": "#2a78d6", "Yes": "#eb6834"}

ax = None
for label, color in churn_colors.items():
    ax = train_split[train_split["Churn Label"] == label].plot(
        kind="scatter",
        x="Longitude",
        y="Latitude",
        c=color,
        s=8,
        alpha=0.35,
        figsize=(7, 8),
        ax=ax,
    )

ax.set_title("Churn by location (training split)")
ax.legend(
    handles=[
        plt.Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            color=color,
            label=f"Churn Label = {label}",
        )
        for label, color in churn_colors.items()
    ],
    frameon=False,
)
