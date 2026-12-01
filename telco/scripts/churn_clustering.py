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
# # High-Risk Customer Clustering (Retention Personas)
#
# Clusters customers flagged as high-risk by the model using **pre-churn
# features only** (no `Churn Category` / `Churn Reason` leakage) so the Head of
# Customer Retention can match each risk group to a tailored retention action.
#
# Retrospective `Churn Category` is inspected *after* clustering solely to
# validate why each persona leaves.

# %%
import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from telco.core.cleaning import TARGET
from telco.core.features import PROTECTION_SERVICES, STREAMING_SERVICES
from telco.core.modeling import POS_LABEL, RANDOM_STATE
from telco.core.paths import (
    DEFAULT_MERGED_FILE,
    DEFAULT_MODEL_FILE,
    DEFAULT_OUT_DIR,
    get_data_paths,
)

CLUSTERING_FEATURES = [
    "Tenure in Months",
    "Monthly Charge",
    "Age",
    "protection_service_count",
    "streaming_service_count",
    "is_fiber",
    "has_dependents",
]

# %% [markdown]
# ## 1. Load Existing Customers & Score with the Model

# %%
paths = get_data_paths()
df = pd.read_excel(DEFAULT_MERGED_FILE, keep_default_na=False, na_values=[""])
status = pd.read_excel(paths["status"])[["Customer ID", "Churn Category"]]
df = df.merge(status, on="Customer ID", how="left")

pipeline = joblib.load(DEFAULT_MODEL_FILE)
X_all = df.drop(columns=[TARGET, "Churn Category"])
pos_idx = list(pipeline.classes_).index(POS_LABEL)

df["churn_prob"] = pipeline.predict_proba(X_all)[:, pos_idx]
df["flagged_high_risk"] = pipeline.predict(X_all) == POS_LABEL

high_risk = df[df["flagged_high_risk"]].copy()
print(
    f"High-risk customers flagged by the model: {len(high_risk):,} of {len(df):,} "
    f"({len(high_risk) / len(df) * 100:.1f}%)"
)

# %% [markdown]
# ## 2. Prepare Pre-Churn Clustering Features & Check `k = 2..5`

# %%
high_risk["protection_service_count"] = (
    high_risk[PROTECTION_SERVICES].eq("Yes").sum(axis=1)
)
high_risk["streaming_service_count"] = (
    high_risk[STREAMING_SERVICES].eq("Yes").sum(axis=1)
)
high_risk["is_fiber"] = (high_risk["Internet Type"] == "Fiber Optic").astype(int)
high_risk["is_m2m"] = (high_risk["Contract"] == "Month-to-Month").astype(int)
high_risk["has_dependents"] = (high_risk["Number of Dependents"] > 0).astype(int)
high_risk["churn_bin"] = (high_risk[TARGET] == POS_LABEL).astype(int)

X_cluster = StandardScaler().fit_transform(high_risk[CLUSTERING_FEATURES])

print("\nSilhouette scores (pre-churn features):")
for k in (2, 3, 4, 5):
    km_k = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE).fit(X_cluster)
    score = silhouette_score(X_cluster, km_k.labels_)
    print(f"  k={k}: silhouette = {score:.3f}")

# %% [markdown]
# ## 3. Fit 3 Actionable Retention Personas & Profile Results

# %%
kmeans = KMeans(n_clusters=3, n_init=20, random_state=RANDOM_STATE).fit(X_cluster)
high_risk["cluster_id"] = kmeans.labels_

# Assign stable persona names from cluster characteristics (independent of KMeans ID order)
cluster_means = high_risk.groupby("cluster_id")[
    ["is_fiber", "Tenure in Months", "Monthly Charge"]
].mean()
non_fiber_id = int(cluster_means["is_fiber"].idxmin())
remaining_ids = [cid for cid in cluster_means.index if cid != non_fiber_id]
power_user_id = int(cluster_means.loc[remaining_ids, "Tenure in Months"].idxmax())
new_fiber_id = next(cid for cid in remaining_ids if cid != power_user_id)

persona_names = {
    new_fiber_id: "New Unprotected Fiber",
    power_user_id: "High-Value Power Users",
    non_fiber_id: "Early Low-Spend Non-Fiber",
}
recommended_actions = {
    "New Unprotected Fiber": "Priority call: free Tech Support/Security trial + 1-year contract offer",
    "High-Value Power Users": "VIP retention: loyalty discount / price-lock off Month-to-Month",
    "Early Low-Spend Non-Fiber": "Low-cost digital outreach (email/SMS or Fiber upgrade)",
}

high_risk["persona"] = high_risk["cluster_id"].map(persona_names)
high_risk["recommended_action"] = high_risk["persona"].map(recommended_actions)

summary = (
    high_risk.groupby("persona")
    .agg(
        customers=("Customer ID", "size"),
        actual_churn_pct=("churn_bin", lambda s: s.mean() * 100),
        avg_tenure_mo=("Tenure in Months", "mean"),
        avg_monthly_usd=("Monthly Charge", "mean"),
        monthly_rev_risk_usd=("Monthly Charge", "sum"),
        pct_fiber=("is_fiber", lambda s: s.mean() * 100),
        pct_m2m=("is_m2m", lambda s: s.mean() * 100),
        avg_protection_addons=("protection_service_count", "mean"),
        avg_streaming_addons=("streaming_service_count", "mean"),
    )
    .sort_values("monthly_rev_risk_usd", ascending=False)
    .reset_index()
)
summary["rev_risk_share_pct"] = (
    summary["monthly_rev_risk_usd"] / summary["monthly_rev_risk_usd"].sum() * 100
)

print("\n--- High-Risk Retention Personas ---")
print(summary.to_string(index=False, float_format=lambda x: f"{x:,.1f}"))

# %% [markdown]
# ## 4. Retrospective Churn Reason Check & Export

# %%
print("\n--- Top Retrospective Churn Categories (Churned Customers Only) ---")
churned_hr = high_risk[high_risk["churn_bin"] == 1]
for persona in summary["persona"]:
    grp = churned_hr[churned_hr["persona"] == persona]
    top_cats = grp["Churn Category"].value_counts(normalize=True).head(3)
    formatted = ", ".join(f"{cat} ({pct * 100:.0f}%)" for cat, pct in top_cats.items())
    print(f"  {persona}: {formatted}")

export_cols = [
    "Customer ID",
    "churn_prob",
    "persona",
    "recommended_action",
    "Contract",
    "Tenure in Months",
    "Monthly Charge",
    "Internet Type",
    "protection_service_count",
    "streaming_service_count",
    TARGET,
]
out_csv = DEFAULT_OUT_DIR / "high_risk_clusters.csv"
high_risk[export_cols].sort_values("churn_prob", ascending=False).to_csv(
    out_csv, index=False
)
print(f"\nExported {len(high_risk):,} prioritized customer assignments to {out_csv}")
