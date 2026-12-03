import pandas as pd
import pytest

from src.models.prediction_service import predict_medical_cost


class DummyModel:
    def predict(self, df):
        return [2500.50]


class NegativePredictionModel:
    def predict(self, df):
        return [-100]


def test_successful_prediction():
    model = DummyModel()
    input_data = pd.DataFrame({"age": [30]})

    result = predict_medical_cost(model, input_data)

    assert result == 2500.50
    assert isinstance(result, float)


def test_empty_input():
    model = DummyModel()
    input_data = pd.DataFrame()

    with pytest.raises(ValueError, match="cannot be empty"):
        predict_medical_cost(model, input_data)


def test_invalid_input_type():
    model = DummyModel()

    with pytest.raises(TypeError, match="pandas DataFrame"):
        predict_medical_cost(model, {"age": 30})


def test_negative_prediction():
    model = NegativePredictionModel()
    input_data = pd.DataFrame({"age": [30]})

    with pytest.raises(ValueError, match="negative prediction"):
        predict_medical_cost(model, input_data)
