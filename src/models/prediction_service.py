import pandas as pd
import logging

logger = logging.getLogger(__name__)


def predict_medical_cost(model, input_data):
    """
    Generate medical insurance cost prediction.
    """

    if not isinstance(input_data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if input_data.empty:
        raise ValueError("Input data cannot be empty.")

    try:
        prediction = model.predict(input_data)

        result = float(prediction[0])

        if result < 0:
            raise ValueError("Model returned a negative prediction.")

        logger.info("Prediction generated successfully.")

        return result

    except Exception:
        logger.exception("Prediction failed.")
        raise
