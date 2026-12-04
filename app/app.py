import time

import numpy as np
import pandas as pd
import streamlit as st
import altair as alt

import app_config
from config import MODEL_PATH, HISTORY_PATH

from src.models.model_loader import load_model
from src.models.prediction_service import predict_medical_cost
from src.utils.logger import setup_logger
from src.utils.validation import validate_prediction_input
from src.features.feature_engineering import create_engineered_features

# Load trained model
model = load_model(MODEL_PATH)
logger = setup_logger()
logger.info("Medical Insurance Prediction App started.")



st.title("🏥 Medical Insurance Cost Prediction")


st.markdown("""
<style>
    .stApp {
        background-color: #F4F8FC;
    }

    [data-testid="stSidebar"] {
        background-color: #123B63;
    }

    [data-testid="stSidebar"] * {
        color: white !important;
    }

    h1, h2, h3 {
        color: #123B63;
    }

    div[data-testid="stMetric"] {
        background-color: white;
        border: 1px solid #DCE6F1;
        padding: 20px;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(18, 59, 99, 0.08);
    }

    div.stButton > button,
    div.stFormSubmitButton > button {
        background-color: #1769AA;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 8px 20px;
        font-weight: 600;
    }

    div.stButton > button:hover,
    div.stFormSubmitButton > button:hover {
        background-color: #0D4F87;
        color: white;
    }

    /* Download Button Styling */

div[data-testid="stDownloadButton"] button {
    background-color: #1769AA !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 10px 20px !important;
    font-weight: 600 !important;
}

div[data-testid="stDownloadButton"] button p {
    color: #FFFFFF !important;
}

div[data-testid="stDownloadButton"] button:hover {
    background-color: #123B63 !important;
    color: #FFFFFF !important;
}

    
    /* Main content text visibility */
    [data-testid="stAppViewContainer"] h1,
    [data-testid="stAppViewContainer"] h2,
    [data-testid="stAppViewContainer"] h3,
    [data-testid="stAppViewContainer"] p {
        color: #18324B !important;
    }

    /* Metric cards */
    [data-testid="stMetricLabel"],
    [data-testid="stMetricValue"] {
        color: #18324B !important;
    }

    /* Information message */
    [data-testid="stAlert"] {
        background-color: #DCEEFF;
        color: #123B63 !important;
        border: 1px solid #B8D8F5;
    }

    
    /* Fix sidebar text visibility */
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span {
        color: #FFFFFF !important;
    }

    /* Fix information message */
    [data-testid="stAlert"] {
        background-color: #DCEEFF !important;
        color: #123B63 !important;
    }

    [data-testid="stAlert"] * {
        color: #123B63 !important;
    }

    /* Fix About Model list visibility */
[data-testid="stAppViewContainer"] li {
    color: #18324B !important;
}

[data-testid="stAppViewContainer"] ul {
    color: #18324B !important;
}


</style>
""", unsafe_allow_html=True)


st.sidebar.title("🏥 Medical AI")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Cost Prediction",
        "About Model"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("Medical Insurance Cost Prediction")


if page == "Dashboard":
    st.header("📊 Dashboard")
    st.write("Welcome to the Medical Insurance Cost Prediction Dashboard.")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("ML Model", "Gradient Boosting")
    col2.metric("MAE", "1,764.85")
    col3.metric("RMSE", "2,841.06")
    col4.metric("R² Score", "0.18")


    st.markdown("""
    <div style="
        background-color: #DCEEFF;
        color: #123B63;
        padding: 16px;
        border-radius: 10px;
        border-left: 5px solid #1769AA;
        font-size: 15px;
    ">
        <b>ℹ️ Model Information:</b>
        The model provides estimated medical costs.
        Predictions have limitations and should not be treated
        as guaranteed costs.
    </div>
    """, unsafe_allow_html=True)


    st.markdown("---")
    st.subheader("📊 Model Feature Importance")

    try:
        feature_names = model[:-1].get_feature_names_out()
        importances = model[-1].feature_importances_

        importance_df = pd.DataFrame({
            "Feature": feature_names,
            "Importance": importances
        })

        importance_df = importance_df.sort_values(
            by="Importance", ascending=False
        ).head(10)

        feature_chart = alt.Chart(importance_df).mark_bar(
            color="#1769AA",
            cornerRadiusEnd=5
        ).encode(
            x=alt.X(
                "Importance:Q",
                title="Feature Importance",
                axis=alt.Axis(
                    labelColor="#18324B",
                    titleColor="#123B63",
                    gridColor="#E5EDF5"
                )
            ),
            y=alt.Y(
                "Feature:N",
                sort="-x",
                title="Features",
                axis=alt.Axis(
                    labelColor="#18324B",
                    titleColor="#123B63"
                )
            ),
            tooltip=["Feature", "Importance"]
        ).properties(
            height=350,
            background="#FFFFFF"
        ).configure_view(
            stroke="#FFFFFF"
        ).configure(
            axis=alt.Axis(
                labelFontSize=12,
                titleFontSize=13
            )
        )

        st.altair_chart(
            feature_chart,
            use_container_width=True
        )

    except Exception as e:
        st.error(f"Feature Importance Error: {e}")

    st.markdown("---")
    st.subheader("📜 Prediction History")

    st.markdown("### 🔍 Filter Prediction History")

    start_date = st.date_input(
        "Start Date",
        value=pd.to_datetime("2026-01-01").date()
    )

    end_date = st.date_input(
        "End Date",
        value=pd.Timestamp.now().date()
    )
    if start_date > end_date:
        st.markdown("""
<div style="
    background-color: #FFF3CD;
    color: #664D03;
    padding: 14px;
    border-radius: 8px;
    border: 1px solid #FFDA6A;
    font-weight: 600;
">
    ⚠️ Start Date cannot be later than End Date.
</div>
""", unsafe_allow_html=True)
        st.stop()

    if HISTORY_PATH.exists():
        filtered_df = pd.read_csv(HISTORY_PATH)
        filtered_df["prediction_date"] = pd.to_datetime(
            filtered_df["prediction_date"]
        )

        filtered_df = filtered_df[
            (filtered_df["prediction_date"] >= pd.Timestamp(start_date)) &
            (filtered_df["prediction_date"] < (
                pd.Timestamp(end_date) + pd.Timedelta(days=1)
            ))
        ]

        if not filtered_df.empty:
            # Prediction Summary Metrics

            total_predictions = len(filtered_df)

            average_cost = filtered_df["predicted_annual_cost"].mean()

            highest_cost = filtered_df["predicted_annual_cost"].max()

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Total Predictions",
                total_predictions
            )

            col2.metric(
                "Average Predicted Cost",
                f"{average_cost:,.2f}"
            )

            col3.metric(
                "Highest Predicted Cost",
                f"{highest_cost:,.2f}"
            )
            st.download_button(
                label="📥 Download Prediction History",
                data=filtered_df.to_csv(index=False).encode("utf-8"),
                file_name="prediction_history.csv",
                mime="text/csv"
            )
            display_df = filtered_df[
    ["prediction_date", "predicted_annual_cost"]
].copy()

            display_df["prediction_date"] = pd.to_datetime(
                display_df["prediction_date"]
            )

            display_df = display_df.sort_values(
                by="prediction_date", ascending=False
            )

            display_df = display_df.rename(columns={
                "prediction_date": "Prediction Date",
                "predicted_annual_cost": "Estimated Annual Cost"
            })

            st.dataframe(
                display_df,
                column_config={
                    "Prediction Date": st.column_config.DatetimeColumn(
                        "Prediction Date",
                        format="DD MMM YYYY, hh:mm A"
                    ),
                    "Estimated Annual Cost": st.column_config.NumberColumn(
                        "Estimated Annual Cost",
                        format="%.2f"
                    )
                },
                use_container_width=True,
                hide_index=True
            )

            st.markdown("---")
            st.subheader("📈 Prediction Cost Trend")

            trend_df = filtered_df.copy()

            trend_df["prediction_date"] = pd.to_datetime(
                trend_df["prediction_date"]
            )

            trend_df = trend_df.sort_values("prediction_date")

            trend_df = trend_df.reset_index(drop=True)

            trend_df["Prediction Number"] = range(
                1, len(trend_df) + 1
            )

            trend_chart = alt.Chart(trend_df).mark_line(
                color="#1769AA",
                point=alt.OverlayMarkDef(
                    color="#1769AA",
                    filled=True,
                    size=65
                )
            ).encode(
                x=alt.X(
                    "Prediction Number:Q",
                    title="Prediction Number",
                    axis=alt.Axis(
                        labelColor="#18324B",
                        titleColor="#123B63",
                        gridColor="#E5EDF5"
                    )
                ),
                y=alt.Y(
                    "predicted_annual_cost:Q",
                    title="Estimated Medical Cost",
                    axis=alt.Axis(
                        labelColor="#18324B",
                        titleColor="#123B63",
                        gridColor="#E5EDF5"
                    )
                ),
                tooltip=[
                    "Prediction Number",
                    "predicted_annual_cost"
                ]
            ).properties(
                height=300,
                background="#FFFFFF"
            ).configure_view(
                stroke="#FFFFFF"
            ).configure(
                axis=alt.Axis(
                    labelFontSize=12,
                    titleFontSize=13
                )
            )

            st.altair_chart(
                trend_chart,
                use_container_width=True
            )

            st.caption(
                f"Total Predictions: {len(filtered_df)}"
            )
        else:
            st.markdown("""
            <div style="
                background-color: #DCEEFF;
                color: #123B63;
                padding: 14px;
                border-radius: 8px;
                border: 1px solid #B8D8F5;
                font-weight: 600;
            ">
                ℹ️ No predictions found for the selected date range.
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info("No prediction history available yet.")



elif page == "About Model":
    st.header("ℹ️ About the Model")

    st.write("""
    This application uses a Gradient Boosting Regressor
    to estimate annual medical insurance costs.

    **Model Performance**
    - MAE: 1,764.85
    - RMSE: 2,841.06
    - R² Score: 0.18

    **Note:** The model currently has limited predictive accuracy.
    Results are estimates, not financial or medical advice.
    """)
elif page == "Cost Prediction":
    st.write(
        "Predict annual medical insurance costs using machine learning."
    )

    st.header("Enter Patient Details")


    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input("Age", min_value=0, max_value=100, value=30)
            bmi = st.number_input("BMI", min_value=0.0, value=25.0)
            income = st.number_input("Annual Income", min_value=0.0, value=50000.0)
            household_size = st.number_input("Household Size", min_value=1, value=2)
            dependents = st.number_input("Dependents", min_value=0, value=0)

        with col2:
            sex = st.selectbox("Sex", ["male", "female"])
            region = st.selectbox("Region", ["north", "south", "east", "west"])
            urban_rural = st.selectbox("Urban/Rural", ["urban", "rural"])
            smoker = st.selectbox("Smoking Status", ["never", "former", "current"])
            marital_status = st.selectbox(
                "Marital Status", ["single", "married", "divorced", "widowed"]
            )

        col1, col2 = st.columns(2)

        with col1:
            education = st.selectbox(
                "Education", ["high_school", "graduate", "postgraduate", "other"]
            )
            employment_status = st.selectbox(
                "Employment Status", ["employed", "unemployed", "self_employed", "retired"]
            )
            alcohol_freq = st.selectbox(
                "Alcohol Frequency", ["never", "occasional", "frequent", "unknown"]
            )
            plan_type = st.selectbox("Plan Type", ["basic", "standard", "premium"])
            network_tier = st.selectbox("Network Tier", ["tier_1", "tier_2", "tier_3"])

        with col2:
            visits_last_year = st.number_input("Visits Last Year", min_value=0, value=2)
            hospitalizations_last_3yrs = st.number_input(
                "Hospitalizations (Last 3 Years)", min_value=0, value=0
            )
            days_hospitalized_last_3yrs = st.number_input(
                "Days Hospitalized (Last 3 Years)", min_value=0, value=0
            )
            medication_count = st.number_input("Medication Count", min_value=0, value=0)
            policy_term_years = st.number_input("Policy Term (Years)", min_value=1, value=1)

        col1, col2 = st.columns(2)

        with col1:
            systolic_bp = st.number_input("Systolic BP", min_value=0, value=120)
            diastolic_bp = st.number_input("Diastolic BP", min_value=0, value=80)
            ldl = st.number_input("LDL", min_value=0.0, value=100.0)
            hba1c = st.number_input("HbA1c", min_value=0.0, value=5.5)
            deductible = st.number_input("Deductible", min_value=0.0, value=1000.0)

        with col2:
            copay = st.number_input("Copay", min_value=0.0, value=25.0)
            provider_quality = st.number_input("Provider Quality", min_value=0.0, value=3.0)
            policy_changes_last_2yrs = st.number_input(
                "Policy Changes (Last 2 Years)", min_value=0, value=0
            )

        st.subheader("Medical Conditions")

        col1, col2 = st.columns(2)

        with col1:
            hypertension = st.selectbox("Hypertension", [0, 1])
            diabetes = st.selectbox("Diabetes", [0, 1])
            asthma = st.selectbox("Asthma", [0, 1])
            copd = st.selectbox("COPD", [0, 1])
            cardiovascular_disease = st.selectbox("Cardiovascular Disease", [0, 1])

        with col2:
            cancer_history = st.selectbox("Cancer History", [0, 1])
            kidney_disease = st.selectbox("Kidney Disease", [0, 1])
            liver_disease = st.selectbox("Liver Disease", [0, 1])
            arthritis = st.selectbox("Arthritis", [0, 1])
            mental_health = st.selectbox("Mental Health Condition", [0, 1])

        chronic_count = (
            hypertension + diabetes + asthma + copd
            + cardiovascular_disease + cancer_history
            + kidney_disease + liver_disease + arthritis
            + mental_health
        )

        st.subheader("Medical Procedures")

        col1, col2 = st.columns(2)

        with col1:
            proc_imaging_count = st.number_input("Imaging Procedures", min_value=0, value=0)
            proc_surgery_count = st.number_input("Surgery Procedures", min_value=0, value=0)
            proc_physio_count = st.number_input("Physiotherapy Procedures", min_value=0, value=0)

        with col2:
            proc_consult_count = st.number_input("Consultation Procedures", min_value=0, value=0)
            proc_lab_count = st.number_input("Lab Procedures", min_value=0, value=0)

        st.subheader("Major Procedure")
        had_major_procedure = st.selectbox("Had Major Procedure", [0, 1])

        submitted = st.form_submit_button("Predict Medical Cost")

    if submitted:
        current_time = time.time()
        last_time = st.session_state.get("last_prediction_time", 0)

        if current_time - last_time < 5:
            st.markdown("""
<div style="
    background-color: #FFF3CD;
    color: #664D03;
    padding: 14px;
    border-radius: 8px;
    border: 1px solid #FFDA6A;
    font-weight: 600;
">
    ⚠️ Please wait before submitting another prediction.
</div>
""", unsafe_allow_html=True)
            st.stop()

        st.session_state["last_prediction_time"] = current_time

        

        input_data = pd.DataFrame([{
            "age": age,
            "sex": sex,
            "region": region,
            "urban_rural": urban_rural,
            "income": income,
            "education": education,
            "marital_status": marital_status,
            "employment_status": employment_status,
            "household_size": household_size,
            "dependents": dependents,
            "bmi": bmi,
            "smoker": smoker,
            "alcohol_freq": alcohol_freq,
            "visits_last_year": visits_last_year,
            "hospitalizations_last_3yrs": hospitalizations_last_3yrs,
            "days_hospitalized_last_3yrs": days_hospitalized_last_3yrs,
            "medication_count": medication_count,
            "systolic_bp": systolic_bp,
            "diastolic_bp": diastolic_bp,
            "ldl": ldl,
            "hba1c": hba1c,
            "plan_type": plan_type,
            "network_tier": network_tier,
            "deductible": deductible,
            "copay": copay,
            "policy_term_years": policy_term_years,
            "policy_changes_last_2yrs": policy_changes_last_2yrs,
            "provider_quality": provider_quality,
            "chronic_count": chronic_count,
            "hypertension": hypertension,
            "diabetes": diabetes,
            "asthma": asthma,
            "copd": copd,
            "cardiovascular_disease": cardiovascular_disease,
            "cancer_history": cancer_history,
            "kidney_disease": kidney_disease,
            "liver_disease": liver_disease,
            "arthritis": arthritis,
            "mental_health": mental_health,
            "proc_imaging_count": proc_imaging_count,
            "proc_surgery_count": proc_surgery_count,
            "proc_physio_count": proc_physio_count,
            "proc_consult_count": proc_consult_count,
            "proc_lab_count": proc_lab_count,
            "had_major_procedure": had_major_procedure,
            
        }])
        input_data = create_engineered_features(input_data)
        try:
            validated_input = validate_prediction_input(input_data)
            prediction = predict_medical_cost(model, validated_input)
            history_data = input_data.copy()
            history_data["predicted_annual_cost"] = prediction
            history_data["prediction_date"] = pd.Timestamp.now()

            HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)

            if HISTORY_PATH.exists():
                history_data.to_csv(
                    HISTORY_PATH, mode="a", header=False, index=False
                )
            else:
                history_data.to_csv(HISTORY_PATH, index=False)

            st.markdown("""
<div style="
    background-color: #D1FAE5;
    color: #065F46;
    padding: 16px;
    border-radius: 8px;
    font-weight: 600;
    border: 1px solid #A7F3D0;
">
    ✅ Prediction Generated Successfully!
</div>
""", unsafe_allow_html=True)
            st.subheader("Predicted Annual Medical Cost")
            st.metric(
                label="Estimated Medical Cost",
                value=f"{prediction:,.2f}"
            )

        except Exception as e:
            st.error(f"Prediction Error: {e}")


 
