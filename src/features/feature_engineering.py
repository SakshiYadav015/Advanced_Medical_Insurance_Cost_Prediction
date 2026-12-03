def create_engineered_features(df):
    """
    Create additional medical insurance features.
    """

    df = df.copy()

    required_columns = [
        "days_hospitalized_last_3yrs",
        "hospitalizations_last_3yrs",
        "proc_imaging_count",
        "proc_surgery_count",
        "proc_physio_count",
        "proc_consult_count",
        "proc_lab_count",
        "visits_last_year",
        "household_size",
    ]

    missing = [col for col in required_columns if col not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["avg_hospital_stay"] = df["days_hospitalized_last_3yrs"] / df[
        "hospitalizations_last_3yrs"
    ].replace(0, 1)

    df.loc[df["hospitalizations_last_3yrs"] == 0, "avg_hospital_stay"] = 0

    procedure_columns = [
        "proc_imaging_count",
        "proc_surgery_count",
        "proc_physio_count",
        "proc_consult_count",
        "proc_lab_count",
    ]

    df["total_procedures"] = df[procedure_columns].sum(axis=1)

    df["visits_per_household_member"] = df["visits_last_year"] / df[
        "household_size"
    ].replace(0, 1)

    df.loc[df["household_size"] == 0, "visits_per_household_member"] = 0

    return df
