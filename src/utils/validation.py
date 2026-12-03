import pandas as pd

EXPECTED_FEATURES = [
    "age",
    "sex",
    "region",
    "urban_rural",
    "income",
    "education",
    "marital_status",
    "employment_status",
    "household_size",
    "dependents",
    "bmi",
    "smoker",
    "alcohol_freq",
    "visits_last_year",
    "hospitalizations_last_3yrs",
    "days_hospitalized_last_3yrs",
    "medication_count",
    "systolic_bp",
    "diastolic_bp",
    "ldl",
    "hba1c",
    "plan_type",
    "network_tier",
    "deductible",
    "copay",
    "policy_term_years",
    "policy_changes_last_2yrs",
    "provider_quality",
    "chronic_count",
    "hypertension",
    "diabetes",
    "asthma",
    "copd",
    "cardiovascular_disease",
    "cancer_history",
    "kidney_disease",
    "liver_disease",
    "arthritis",
    "mental_health",
    "proc_imaging_count",
    "proc_surgery_count",
    "proc_physio_count",
    "proc_consult_count",
    "proc_lab_count",
    "had_major_procedure",
    "avg_hospital_stay",
    "total_procedures",
    "visits_per_household_member",
]


def validate_prediction_input(df):

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Input data cannot be empty.")

    missing = [col for col in EXPECTED_FEATURES if col not in df.columns]

    extra = [col for col in df.columns if col not in EXPECTED_FEATURES]

    if missing:
        raise ValueError(f"Missing features: {missing}")

    if extra:
        raise ValueError(f"Unexpected features: {extra}")

    if df[EXPECTED_FEATURES].isnull().any().any():
        raise ValueError("Input contains missing values.")

    return df[EXPECTED_FEATURES].copy()
