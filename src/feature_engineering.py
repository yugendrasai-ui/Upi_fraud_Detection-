"""
Feature Engineering Module.
This module translates raw transaction data into behavioral signals.
We focus on:
1. Temporal Patterns (Cyclical Encoding)
2. Transaction Velocity (Frequency of activity)
3. Spending Deviations (Z-Scores)
4. Merchant Risk Profiling
"""

import pandas as pd
import numpy as np

def create_behavioral_features(df):
    """
    Main feature engineering pipeline. 
    Transforms a raw dataframe into an enriched feature set.
    """
    
    # --- 1. Temporal & Cyclical Features ---
    # We use Sin/Cos encoding to preserve the circular nature of time.
    # e.g., Hour 23 and Hour 0 should be mathematically close.
    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df['hour'] = df['timestamp'].dt.hour
        df['day_of_week_num'] = df['timestamp'].dt.dayofweek
        
        # Cyclical encoding for Hour (24h period)
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        
        # Cyclical encoding for Day of Week (7d period)
        df['day_sin'] = np.sin(2 * np.pi * df['day_of_week_num'] / 7)
        df['day_cos'] = np.cos(2 * np.pi * df['day_of_week_num'] / 7)
        
        # Rule-based flag for high-risk nighttime transactions
        df['is_night'] = df['hour'].apply(lambda x: 1 if x < 6 or x > 22 else 0)
    
    # --- 2. Synthetic User Profiling ---
    # Since individual 'User IDs' are often anonymized or missing, we create a
    # coarse profile proxy using Bank + State + Age Group.
    proxy_cols = ['sender_bank', 'sender_state', 'sender_age_group']
    if all(col in df.columns for col in proxy_cols):
        df['profile_id'] = df[proxy_cols].astype(str).agg('-'.join, axis=1)
        
        # A. Transaction Velocity: How many times has this profile transacted in this specific hour?
        # High velocity is a strong indicator of automated attacks or bot activity.
        df['tx_velocity_hour'] = df.groupby(['profile_id', 'hour'])['transaction type'].transform('count')
        
        # B. Amount Z-Score: Distance from the profile's average spending.
        # Z = (Value - Mean) / StdDev. 
        # Identifies transactions that are significantly larger than a user's normal habit.
        amt_col = 'amount (INR)'
        if amt_col in df.columns:
            profile_stats = df.groupby('profile_id')[amt_col].agg(['mean', 'std']).fillna(0).reset_index()
            df = df.merge(profile_stats, on='profile_id', how='left')
            
            # Use small epsilon (1e-9) to avoid division by zero
            df['amt_z_score'] = (df[amt_col] - df['mean']) / (df['std'] + 1e-9)
            df.loc[df['std'] == 0, 'amt_z_score'] = 0
            
            # Naturalize the dataframe by dropping intermediate stats
            df.drop(columns=['mean', 'std', 'profile_id'], inplace=True)
            
    # --- 3. Merchant Interaction Features ---
    # Assigns a risk based on the frequency of transactions for a specific category.
    if 'merchant_category' in df.columns:
        df['merchant_risk_score'] = df.groupby('merchant_category')['amount (INR)'].transform('count')
        
    # --- 4. Advanced Cross-Feature Interactions ---
    # Identifying 'Compound Signals' like high-velocity combined with high-amounts.
    if 'amt_z_score' in df.columns and 'tx_velocity_hour' in df.columns:
        df['velocity_amt_interact'] = df['tx_velocity_hour'] * df['amt_z_score']
    
    if 'amt_z_score' in df.columns and 'merchant_risk_score' in df.columns:
        df['amt_merchant_interact'] = df['amt_z_score'] * df['merchant_risk_score']
        
    return df
