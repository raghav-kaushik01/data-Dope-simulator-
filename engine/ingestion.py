
import pandas as pd
from pathlib import Path


def load_csv(file_path):
    """
    Load a CSV dataset and return a Pandas DataFrame.
    """

    path = Path(file_path)

    # Check if file exists
    if not path.exists():
        raise FileNotFoundError("Dataset file does not exist.")

    # Check if path is a file
    if not path.is_file():
        raise ValueError("Provided path is not a file.")

    # Check file extension
    if path.suffix.lower() != ".csv":
        raise ValueError("Only CSV files are supported.")

    # Check if file is empty
    if path.stat().st_size == 0:
        raise ValueError("CSV file is empty.")

    # Read CSV
    try:
        df = pd.read_csv(path)

    except pd.errors.EmptyDataError:
        raise ValueError("CSV contains no readable data.")

    # Check if columns exist
    if len(df.columns) == 0:
        raise ValueError("CSV contains no columns.")

    return df
