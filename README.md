# 🏥 Advanced Medical Insurance Cost Prediction
### An End-to-End Machine Learning Project | Python • Scikit-learn • Streamlit

<p align="center">
  <strong>Predictive Analytics | Healthcare Data Science | Machine Learning | Interactive Web Application</strong>
</p>

## 📌 Project Overview

Healthcare expenses can vary significantly depending on an individual's demographic characteristics, lifestyle choices, medical history, healthcare utilization, and insurance plan.

**Advanced Medical Insurance Cost Prediction** is an end-to-end Machine Learning project designed to estimate annual medical costs using healthcare, demographic, lifestyle, and insurance-related information.

The project combines data analysis, preprocessing, feature engineering, regression modeling, model evaluation, explainability, and an interactive Streamlit application into one structured solution.

The main objective is to demonstrate how Machine Learning can be applied to healthcare cost estimation through a practical, modular, and reproducible workflow.

## 🎯 Business Problem

Estimating medical insurance costs involves multiple interacting factors. Traditional manual estimation may not consistently account for all available information.

This project explores how historical insurance data can be used to:

- Identify factors associated with medical expenses.
- Analyze relationships between demographic and healthcare variables.
- Develop a regression model for annual medical cost estimation.
- Present model predictions through an interactive application.
- Understand model behavior using feature importance and SHAP analysis.

**Project Goal:** Build an end-to-end predictive analytics solution that transforms structured healthcare data into understandable cost estimates.

## ✨ Key Features

### 1. Data Analysis and Preparation
- Exploratory Data Analysis (EDA)
- Dataset structure and statistical analysis
- Missing-value and data-quality checks
- Data cleaning and preprocessing
- Distribution and relationship analysis

### 2. Feature Engineering
- Average hospital stay calculation
- Total medical procedures calculation
- Healthcare visits per household member
- Preparation of model-ready input features

### 3. Machine Learning
- Regression model development
- Scikit-learn preprocessing pipeline
- Gradient Boosting Regressor
- Model evaluation and performance comparison
- Model persistence using Joblib

### 4. Model Explainability
- Feature importance analysis
- SHAP-based feature analysis
- Interpretation of influential input variables

### 5. Interactive Streamlit Application
- Medical cost prediction interface
- User-friendly input form
- Estimated annual medical cost display
- Dashboard with model performance information
- Feature importance visualization
- Prediction history tracking
- About Model section

### 6. Software Engineering Practices
- Modular Python architecture
- Centralized project configuration
- Input validation
- Logging and exception handling
- Automated unit testing
- Git and GitHub version control

## 🖥️ Application Screenshots

### 1. Dashboard – Overview
![Dashboard Overview](screenshots/01_dashboard_top.png)

### 2. Dashboard – Analysis
![Dashboard Analysis](screenshots/02_dashboard_analysis.png)

### 3. Cost Prediction – Input Form
![Prediction Form](screenshots/03_prediction_form_top.png)

### 4. Cost Prediction – Remaining Form and Result
![Prediction Result](screenshots/04_prediction_form_bottom.png)

### 5. About Model
![About Model](screenshots/05_about_model.png)




## 🧠 Machine Learning Workflow

```text
Raw Dataset
     |
     v
Exploratory Data Analysis
     |
     v
Data Cleaning
     |
     v
Feature Engineering
     |
     v
Preprocessing Pipeline
     |
     v
Gradient Boosting Regressor
     |
     v
Model Evaluation
     |
     v
Feature Importance & SHAP
     |
     v
Saved ML Pipeline
     |
     v
Streamlit Prediction Application
```

## 📊 Dataset Information

- **Dataset:** Medical Insurance Cost Prediction
- **Source:** Kaggle
- **Dataset size:** 100,000 records
- **Original features:** 54 columns
- **Target variable:** `annual_medical_cost`
- **Model input:** 48 features

The input variables cover several categories:

| Category | Example Features |
|---|---|
| Demographic | Age, sex, region, education |
| Lifestyle | BMI, smoking, alcohol frequency |
| Healthcare Utilization | Visits, hospitalizations, medications |
| Medical Information | Blood pressure, LDL, HbA1c |
| Health Conditions | Diabetes, hypertension, asthma |
| Insurance Details | Plan type, deductible, copay |
| Medical Procedures | Imaging, surgery, physiotherapy |

**Dataset Source:**  
https://www.kaggle.com/datasets/mohankrishnathalla/medical-insurance-cost-prediction

Dataset files are excluded from this repository. Users should download the dataset from Kaggle and place the original CSV at `data/raw/medical_insurance.csv`. Please follow the dataset's applicable license and usage conditions.

## ⚙️ Model Development and Evaluation

**Selected Model:** Gradient Boosting Regressor

The selected model is integrated into a Scikit-learn Pipeline containing preprocessing and regression components.

### Evaluation Results

| Evaluation Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | 1,764.85 |
| Root Mean Squared Error (RMSE) | 2,841.06 |
| R² Score | 0.18 |

### Understanding the Results

- **MAE:** Represents the average absolute difference between actual and predicted values.
- **RMSE:** Gives greater weight to larger prediction errors.
- **R² Score:** Indicates how much variation in the target variable is explained by the model.

The current R² score indicates that the model has room for improvement. These results are reported transparently rather than presenting the model as highly accurate.

All evaluation values are in the target variable's original units. Currency has not been independently verified or converted.

## 🛠️ Technology Stack

| Area | Tools and Technologies |
|---|---|
| Programming Language | Python |
| Data Manipulation | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Model Explainability | SHAP |
| Model Serialization | Joblib |
| Web Application | Streamlit |
| Testing | Pytest |
| Code Formatting | Black |
| Code Linting | Flake8 |
| Development Environment | Jupyter Notebook, VS Code |
| Version Control | Git, GitHub |

## 🏗️ Project Architecture

The project follows a modular structure to separate application logic, data processing, feature engineering, model operations, and validation.

```text
Advanced_Medical_Insurance_Cost_Prediction/
│
├── app/
│   ├── app.py
│   └── app_config.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   └── medical_cost_prediction_model.pkl
│
├── notebooks/
│   ├── 01_Data_Exploration.ipynb
│   ├── 02_Data_Cleaning.ipynb
│   ├── 03_Feature_Engineering_Preprocessing.ipynb
│   ├── 04_Model_Development_and_Evaluation.ipynb
│   └── 05_Model_Improvement_and_Explainability.ipynb
│
├── reports/
│   └── figures/
│
├── src/
│   ├── data/
│   ├── features/
│   ├── models/
│   └── utils/
│
├── tests/
├── config.py
├── requirements.txt
├── requirements-dev.txt
├── .gitignore
└── README.md
```

## 🚀 Installation and Execution

### Prerequisites

- Python 3.11
- Git
- pip

### 1. Clone the repository

```bash
git clone https://github.com/SakshiYadav015/Advanced_Medical_Insurance_Cost_Prediction.git
```

### 2. Navigate to the project directory

```bash
cd Advanced_Medical_Insurance_Cost_Prediction
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment

Windows:

```bash
.venv\Scripts\activate
```

### 5. Install project dependencies

```bash
pip install -r requirements.txt
```

### 6. Download and prepare the dataset

Download the dataset from the Kaggle source and place the original CSV in:

```text
data/raw/medical_insurance.csv
```

### 7. Run the Streamlit application

```bash
python -m streamlit run app/app.py
```

The application should open in your default web browser.

## 🧪 Testing and Code Quality

Automated unit tests are implemented using Pytest.

The current test suite covers:

- Prediction input validation
- Missing and unexpected features
- Feature engineering calculations
- Prediction service behavior
- Invalid prediction handling
- Logger functionality

Run the tests:

```bash
python -m pytest tests/ -v
```

**Current test status: 12 tests passed.**

Development dependencies can be installed using:

```bash
pip install -r requirements-dev.txt
```

## 🔍 Further Improvements

Potential areas for further development include:

- Further hyperparameter search and optimization strategies
- Evaluation of additional regression algorithms
- Improving predictive performance, especially for high-cost cases
- More robust cross-validation and model evaluation
- Advanced model explainability
- Database integration for prediction history
- User authentication and role management
- Automated model monitoring
- Cloud deployment and CI/CD integration

These are potential enhancements, not claims about features already implemented.

## ⚠️ Limitations and Disclaimer

This project is intended for educational, portfolio, and machine learning demonstration purposes.

- Predictions are estimates, not guaranteed medical expenses or insurance quotations.
- Model performance is limited by the available dataset and current model configuration.
- The model should not be used as a substitute for professional medical or insurance decisions.
- Dataset currency and units should be verified before interpreting predictions financially.

## 👩‍💻 Author

**Sakshi Yadav**

GitHub: [SakshiYadav015](https://github.com/SakshiYadav015)

Project Repository:  
[Advanced Medical Insurance Cost Prediction](https://github.com/SakshiYadav015/Advanced_Medical_Insurance_Cost_Prediction)

---

**Thank you for exploring this project!**

If you find this project interesting, feel free to explore the notebooks, source code, and machine learning workflow.

⭐ Star the repository if you find it useful.