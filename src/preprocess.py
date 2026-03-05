"""
Preprocessing and Encoding Module.
Categorical encoding is a critical stage here; we use K-Fold Target Encoding
to capture the risk associated with entities (Banks, States) without 
introducing label leakage into the validation sets.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold

def clean_data(df):
    """
    Performs initial data hygiene:
    1. Removes direct duplicates.
    2. Implements Forward Fill (ffill) for minor missing values.
    
    Returns:
        pd.DataFrame: Cleaned dataset.
    """
    df = df.drop_duplicates()
    df = df.ffill()
    return df

def encode_features(df, categorical_cols):
    """
    Standard Label Encoding for non-critical categorical columns.
    Maps string labels to incremental integers.
    """
    le = LabelEncoder()
    for col in categorical_cols:
        if col in df.columns:
            df[col] = le.fit_transform(df[col].astype(str))
    return df

def target_encode_kfold(train_df, test_df, categorical_cols, target_col, n_folds=5, smoothing=10):
    """
    Robust Target Encoding implementation using K-Fold strategy and Smoothing.
    
    Logic:
    - Instead of using the global target average (leakage!), we split the training data.
    - For each fold, we calculate the average target value for a category using 
      OUT-OF-FOLD data only.
    - Smoothing is applied to handle categories with very few instances, pulling 
      them toward the global mean to prevent overfitting.
    
    Args:
        train_df (pd.DataFrame): Training set including target.
        test_df (pd.DataFrame): Test set (labels not used for mapping).
        categorical_cols (list): Columns to encode (Bank, State, etc).
        target_col (str): Target column (fraud_flag).
        smoothing (int): Weight given to the global mean.
        
    Returns:
        tuple: (Encoded Train DF, Encoded Test DF)
    """
    train_encoded = train_df.copy()
    test_encoded = test_df.copy()
    
    # Global mean of target across training set (Base Risk)
    global_mean = train_df[target_col].mean()
    
    for col in categorical_cols:
        new_col_name = f"{col}_risk"
        train_encoded[new_col_name] = np.nan
        
        # Initialize K-Fold split
        kf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
        
        for train_idx, val_idx in kf.split(train_df, train_df[target_col]):
            # Calculate means based on the larger 'In-Fold' data
            fold_train = train_df.iloc[train_idx]
            fold_val = train_df.iloc[val_idx]
            
            # Aggregate Target Stats per Category
            agg = fold_train.groupby(col)[target_col].agg(['count', 'mean'])
            counts = agg['count']
            means = agg['mean']
            
            # Apply Bayesian Smoothing Formula:
            # smooth = (count * mean + m * global_mean) / (count + m)
            smooth = (counts * means + smoothing * global_mean) / (counts + smoothing)
            
            # Map the calculated 'Risk Score' back to the individual validation fold
            train_encoded.loc[train_encoded.index[val_idx], new_col_name] = fold_val[col].map(smooth)
            
        # Fill missing values (for categories not seen in training folds) with the global mean
        train_encoded[new_col_name] = train_encoded[new_col_name].fillna(global_mean)
        
        # Test Set Encoding: Uses the mapping derived from the FULL training set
        agg = train_df.groupby(col)[target_col].agg(['count', 'mean'])
        counts = agg['count']
        means = agg['mean']
        smooth = (counts * means + smoothing * global_mean) / (counts + smoothing)
        
        test_encoded[new_col_name] = test_df[col].map(smooth).fillna(global_mean)
        
        print(f"Applied K-Fold Target Encoding to: {col}")
        
    return train_encoded, test_encoded
