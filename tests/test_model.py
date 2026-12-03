# %% [markdown]
# # Model Artifact Tests
# Validate that the serialized churn model can be loaded and produces valid, consistent predictions before deployment to Hugging Face.

# %%
import numpy as np
import pytest

from telco.core.modeling import load_model
from telco.core.paths import DEFAULT_MODEL_FILE


@pytest.fixture(scope="module")
def model():
    assert DEFAULT_MODEL_FILE.is_file(), "Model artifact not found"
    return load_model(DEFAULT_MODEL_FILE)


def test_model_loading(model):
    assert callable(model.predict)
    assert callable(model.predict_proba)


def test_model_predictions(model, sample_customers):
    predictions = model.predict(sample_customers)

    assert len(predictions) == len(sample_customers)
    assert set(predictions).issubset({"Yes", "No"})


def test_model_probabilities(model, sample_customers):
    probabilities = model.predict_proba(sample_customers)

    assert probabilities.shape == (len(sample_customers), 2)
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    assert np.allclose(probabilities.sum(axis=1), 1)


def test_prediction_consistency(model, sample_customers):
    first = model.predict_proba(sample_customers)
    second = model.predict_proba(sample_customers)

    np.testing.assert_allclose(first, second)
