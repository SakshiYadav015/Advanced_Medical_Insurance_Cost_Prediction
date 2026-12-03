import joblib
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def load_model(model_path):
    """
    Load a trained machine learning model.
    """

    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    try:
        model = joblib.load(model_path)

        logger.info("Model loaded successfully.")

        return model

    except Exception:
        logger.exception("Model loading failed.")
        raise
