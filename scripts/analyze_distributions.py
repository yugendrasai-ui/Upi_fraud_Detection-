"""
Distribution Analysis Script.
Utility to compare feature distributions between Fraud and Non-Fraud classes.
Helps validate the 'Search for Signals' in new behavioral features.
"""

import pandas as pd
import numpy as np
from src import data_loader, preprocess, feature_engineering, config

def analyze():
    """
    Loads data, engineers features, and prints comparative statistics.
    """
    df = data_loader.load_raw_data()
    df = preprocess.clean_data(df)
    
    # Enrich with behavioral signals
    df = feature_engineering.create_behavioral_features(df)
    
    # Split classes for statistical comparison
    fraud = df[df[config.FRAUD_TARGET] == 1]
    non_fraud = df[df[config.FRAUD_TARGET] == 0]
    
    # Features to analyze
    cols_to_check = ['amount (INR)', 'tx_velocity_hour', 'amt_z_score', 'hour', 'is_night']
    
    print("--- Feature Distributions (Fraud vs Non-Fraud) ---")
    for col in cols_to_check:
        if col in df.columns:
            print(f"\nFeature: {col}")
            # Compare Means and Maxima to identify skew and outliers
            print(f"Fraud Mean:     {fraud[col].mean():.4f} (std: {fraud[col].std():.4f})")
            print(f"Non-Fraud Mean: {non_fraud[col].mean():.4f} (std: {non_fraud[col].std():.4f})")
            print(f"Fraud Max:      {fraud[col].max()}")
            print(f"Non-Fraud Max:  {non_fraud[col].max()}")

    # Categorical profiling (Top 5 frequency counts)
    print("\n--- Categorical Distributions ---")
    for col in ['merchant_category', 'sender_state', 'device_type']:
        print(f"\nTop 5 {col} for Fraud:")
        print(fraud[col].value_counts().head(5))
        print(f"Top 5 {col} for Non-Fraud:")
        print(non_fraud[col].value_counts().head(5))

if __name__ == "__main__":
    analyze()
