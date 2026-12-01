# %% [markdown]
# # Quality Gate Tests
# Verify that the quality gate accepts compliant models and rejects models that fail statistical or baseline acceptance criteria.
# %%
import json

import pytest

from tests import check_quality


@pytest.fixture
def valid_metrics():
    return {
        "pr_auc": 0.85,
        "precision": 0.80,
        "recall": 0.75,
        "confusion_matrix": [[63, 6], [8, 24]],
    }


def test_quality_gate_pass(valid_metrics):
    checks = check_quality.evaluate_quality(valid_metrics)

    assert all(check[3] for check in checks)


@pytest.mark.parametrize(
    "metric, value",
    [
        ("pr_auc", 0.70),
        ("precision", 0.50),
        ("recall", 0.55),
    ],
)
def test_quality_gate_fail(valid_metrics, metric, value):
    valid_metrics[metric] = value

    checks = check_quality.evaluate_quality(valid_metrics)

    assert not all(check[3] for check in checks)


def test_baseline_failure(valid_metrics):
    valid_metrics["confusion_matrix"] = [[5, 5], [20, 70]]

    checks = check_quality.evaluate_quality(valid_metrics)

    results = {name: passed for name, _, _, passed in checks}

    assert not results["AP vs baseline"]


def test_invalid_metric(valid_metrics):
    valid_metrics["pr_auc"] = float("nan")

    with pytest.raises(ValueError):
        check_quality.evaluate_quality(valid_metrics)


@pytest.mark.parametrize(
    "ap, expected_exit",
    [(0.85, 0), (0.70, 1)],
)
def test_deployment_decision(valid_metrics, ap, expected_exit, tmp_path, monkeypatch):
    valid_metrics["pr_auc"] = ap

    metrics_file = tmp_path / "model_metrics.json"
    model_file = tmp_path / "telco_pipeline.pkl"

    metrics_file.write_text(json.dumps(valid_metrics))
    model_file.touch()

    monkeypatch.setattr(check_quality, "DEFAULT_METRICS_FILE", metrics_file)
    monkeypatch.setattr(check_quality, "DEFAULT_MODEL_FILE", model_file)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)

    assert check_quality.main() == expected_exit
