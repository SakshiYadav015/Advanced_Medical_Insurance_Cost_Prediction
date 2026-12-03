import pandas as pd

from src.features.feature_engineering import create_engineered_features


def test_engineered_features():
    df = pd.DataFrame(
        {
            "days_hospitalized_last_3yrs": [10, 0],
            "hospitalizations_last_3yrs": [2, 0],
            "proc_imaging_count": [2, 1],
            "proc_surgery_count": [1, 0],
            "proc_physio_count": [3, 2],
            "proc_consult_count": [4, 2],
            "proc_lab_count": [5, 3],
            "visits_last_year": [12, 6],
            "household_size": [4, 2],
        }
    )

    result = create_engineered_features(df)

    assert result.loc[0, "avg_hospital_stay"] == 5
    assert result.loc[1, "avg_hospital_stay"] == 0

    assert result.loc[0, "total_procedures"] == 15
    assert result.loc[1, "total_procedures"] == 8

    assert result.loc[0, "visits_per_household_member"] == 3
    assert result.loc[1, "visits_per_household_member"] == 3


def test_original_dataframe_unchanged():
    df = pd.DataFrame(
        {
            "days_hospitalized_last_3yrs": [10],
            "hospitalizations_last_3yrs": [2],
            "proc_imaging_count": [1],
            "proc_surgery_count": [1],
            "proc_physio_count": [1],
            "proc_consult_count": [1],
            "proc_lab_count": [1],
            "visits_last_year": [8],
            "household_size": [2],
        }
    )

    original_columns = list(df.columns)

    create_engineered_features(df)

    assert list(df.columns) == original_columns
