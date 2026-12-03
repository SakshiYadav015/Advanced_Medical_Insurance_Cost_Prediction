
from pathlib import Path

# Project Root Directory
BASE_DIR = Path(__file__).resolve().parent

# Main Directories
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORT_DIR / "figures"

APP_DIR = BASE_DIR / "app"

# Important Files
MODEL_PATH = MODEL_DIR / "medical_cost_prediction_model.pkl"

RAW_DATA_PATH = RAW_DATA_DIR / "medical_insurance.csv"

PROCESSED_DATA_PATH = (
    PROCESSED_DATA_DIR / "medical_insurance_cleaned.csv"
)

HISTORY_PATH = PROCESSED_DATA_DIR / "prediction_history.csv"
