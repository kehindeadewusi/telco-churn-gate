# %% [markdown]
# # Model Quality Gate
# Evaluate the operational model against predefined statistical criteria and a naive baseline, preventing deployment when requirements are not met.

# %%
import json
import math
import os

from telco.core.paths import DEFAULT_METRICS_FILE, DEFAULT_MODEL_FILE

MIN_AP = 0.80
MIN_PRECISION = 0.60
MIN_RECALL = 0.65


def evaluate_quality(metrics):
    """Evaluate the model against the acceptance criteria."""

    (tn, fp), (fn, tp) = metrics["confusion_matrix"]

    if any(type(n) is not int or n < 0 for n in (tn, fp, fn, tp)):
        raise ValueError("Invalid confusion matrix")

    total = tn + fp + fn + tp

    if not (0 < tp + fn < total):
        raise ValueError("Both target classes must be present")

    baseline = (tp + fn) / total

    ap = metrics["pr_auc"]
    precision = metrics["precision"]
    recall = metrics["recall"]

    for value in (ap, precision, recall):
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Invalid model metric")

    return [
        ("Average Precision", ap, MIN_AP, ap >= MIN_AP),
        ("Precision", precision, MIN_PRECISION, precision >= MIN_PRECISION),
        ("Recall", recall, MIN_RECALL, recall >= MIN_RECALL),
        ("AP vs baseline", ap, baseline, ap > baseline),
    ]


def main():
    """Generate the quality report and return the deployment decision."""

    try:
        if not DEFAULT_MODEL_FILE.is_file():
            raise FileNotFoundError("Model artifact not found")

        metrics = json.loads(DEFAULT_METRICS_FILE.read_text(encoding="utf-8"))

        checks = evaluate_quality(metrics)

    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Quality Gate: FAILED - {error}")
        return 1

    passed = all(check[3] for check in checks)
    verdict = "PASSED" if passed else "FAILED"

    rows = "\n".join(
        f"| {name} | {value:.4f} | {limit:.4f} | {'PASS' if ok else 'FAIL'} |"
        for name, value, limit, ok in checks
    )

    report = f"""## Quality Gate: {verdict}

| Metric | Actual | Required | Status |
|---|---:|---:|---|
{rows}
"""

    print(report)

    report_path = DEFAULT_METRICS_FILE.parent / "quality_report.md"
    report_path.write_text(report, encoding="utf-8")

    if "GITHUB_STEP_SUMMARY" in os.environ:
        with open(
            os.environ["GITHUB_STEP_SUMMARY"],
            "a",
            encoding="utf-8",
        ) as file:
            file.write(report)

    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
