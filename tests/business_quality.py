# %% [markdown]
# # Business Quality Evaluation
# Compare the operational model against a simple business rule and random selection at equal campaign capacity.
# %%
import json
import math

import joblib
import pandas as pd

from telco.core.cleaning import CONTRACT_ORDER, TARGET
from telco.core.modeling import POS_LABEL, evaluate_model, split_data
from telco.core.paths import (
    DEFAULT_MERGED_FILE,
    DEFAULT_METRICS_FILE,
    DEFAULT_MODEL_FILE,
)

CAPACITY = 300


def main():
    data = pd.read_excel(
        DEFAULT_MERGED_FILE,
        keep_default_na=False,
        na_values=[""],
    )

    _, test = split_data(data)
    model = joblib.load(DEFAULT_MODEL_FILE)

    saved = json.loads(DEFAULT_METRICS_FILE.read_text(encoding="utf-8"))

    actual = evaluate_model(model, test)

    # Verify consistency between the model and saved metrics.
    for metric in ("pr_auc", "roc_auc", "precision", "recall", "f1"):
        if not math.isclose(actual[metric], saved[metric]):
            raise ValueError(f"Metric mismatch: {metric}")

    if actual["confusion_matrix"] != saved["confusion_matrix"]:
        raise ValueError("Confusion matrix mismatch")

    X_test = test.drop(columns=[TARGET])
    pos_idx = list(model.classes_).index(POS_LABEL)

    test = test.assign(
        churn=test[TARGET].eq(POS_LABEL),
        score=model.predict_proba(X_test)[:, pos_idx],
        contract_rank=test["Contract"].map(
            {name: i for i, name in enumerate(CONTRACT_ORDER)}
        ),
    )

    capacity = min(CAPACITY, len(test))

    ranked = test.sort_values(
        ["score", "Customer ID"],
        ascending=[False, True],
    )

    rule = test.sort_values(["contract_rank", "Tenure in Months", "Customer ID"])

    reached = {
        "Model ranking": ranked.head(capacity)["churn"].sum(),
        "Business rule": rule.head(capacity)["churn"].sum(),
        "Random selection": capacity * test["churn"].mean(),
    }

    report = pd.DataFrame.from_dict(
        reached, orient="index", columns=["Churners reached"]
    )

    report["Contacts"] = capacity
    report["Precision@K"] = report["Churners reached"] / capacity
    report["Recall@K"] = report["Churners reached"] / test["churn"].sum()
    report["Lift"] = report["Precision@K"] / test["churn"].mean()

    print("Model and saved metrics: CONSISTENT")
    print("\nBusiness Quality Evaluation\n")
    print(report.round(4))

    output = DEFAULT_METRICS_FILE.parent / "business_quality.csv"
    report.to_csv(output)

    gain = reached["Model ranking"] - reached["Business rule"]
    print(f"\nAdditional churners vs business rule: {gain:+.0f}")


if __name__ == "__main__":
    main()
