import pandas as pd
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def load_dataset(file_path):
    """
    Load a CSV dataset safely.
    """

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    try:
        df = pd.read_csv(file_path)

        if df.empty:
            raise ValueError("Dataset is empty.")

        logger.info("Dataset loaded successfully.")

        return df

    except Exception as error:
        logger.exception("Dataset loading failed.")
        raise error
