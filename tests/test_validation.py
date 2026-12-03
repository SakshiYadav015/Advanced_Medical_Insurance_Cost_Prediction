
import pandas as pd
import pytest

from src.utils.validation import (
    EXPECTED_FEATURES,
    validate_prediction_input,
)


def test_valid_input():
    df = pd.DataFrame(
        [[1] * len(EXPECTED_FEATURES)],
        columns=EXPECTED_FEATURES,
    )

    result = validate_prediction_input(df)

    assert list(result.columns) == EXPECTED_FEATURES
    assert len(result) == 1


def test_missing_feature():
    columns = EXPECTED_FEATURES[:-1]
    df = pd.DataFrame([[1] * len(columns)], columns=columns)

    with pytest.raises(ValueError, match="Missing features"):
        validate_prediction_input(df)


def test_extra_feature():
    df = pd.DataFrame(
        [[1] * (len(EXPECTED_FEATURES) + 1)],
        columns=EXPECTED_FEATURES + ["extra_column"],
    )

    with pytest.raises(ValueError, match="Unexpected features"):
        validate_prediction_input(df)


def test_empty_input():
    df = pd.DataFrame(columns=EXPECTED_FEATURES)

    with pytest.raises(ValueError, match="cannot be empty"):
        validate_prediction_input(df)


def test_missing_values():
    df = pd.DataFrame(
        [[1] * len(EXPECTED_FEATURES)],
        columns=EXPECTED_FEATURES,
    )
    df.loc[0, "age"] = None

    with pytest.raises(ValueError, match="missing values"):
        validate_prediction_input(df)
