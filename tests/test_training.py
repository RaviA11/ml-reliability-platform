import pytest
import torch

from app.model_service import ModelService
from tests.conftest import TEST_INPUT_FEATURES
from training.model import BinaryClassifier


def test_binary_classifier_output_shape() -> None:
    model = BinaryClassifier(input_features=TEST_INPUT_FEATURES)
    batch = torch.randn(8, TEST_INPUT_FEATURES)

    output = model(batch)

    assert output.shape == (8, 1)


def test_model_service_loads_bundle_and_predicts() -> None:
    service = ModelService()

    assert service.input_features == TEST_INPUT_FEATURES
    assert len(service.feature_names) == TEST_INPUT_FEATURES

    result = service.predict([0.0] * TEST_INPUT_FEATURES)

    assert set(result.keys()) == {
        "prediction",
        "confidence",
        "threshold",
    }
    assert result["prediction"] in (0, 1)
    assert 0.0 <= result["confidence"] <= 1.0


def test_model_service_rejects_wrong_feature_count() -> None:
    service = ModelService()

    with pytest.raises(ValueError):
        service.predict([0.0] * (TEST_INPUT_FEATURES + 1))
