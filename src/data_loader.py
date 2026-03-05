"""
Data Loader Utility Module.
Handles ingestion of raw CSV files and exporting of processed datasets.
"""

import pandas as pd
import os
from . import config

def load_raw_data(filename='upi_transactions_2024.csv'):
    """
    Loads the raw UPI dataset from the configured raw data directory.
    
    Args:
        filename (str): Name of the CSV file.
        
    Returns:
        pd.DataFrame: Loaded dataset.
        
    Raises:
        FileNotFoundError: If the dataset is missing from the expected path.
    """
    path = os.path.join(config.DATA_RAW, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found at {path}. Please check data/raw/")
    return pd.read_csv(path)

def save_processed_data(df, filename='processed_data.csv'):
    """
    Exports the transformed dataframe to the processed data directory.
    
    Args:
        df (pd.DataFrame): The dataframe to save.
        filename (str): Desired output filename.
    """
    path = os.path.join(config.DATA_PROCESSED, filename)
    df.to_csv(path, index=False)
    print(f"Processed data successfully saved to {path}")
