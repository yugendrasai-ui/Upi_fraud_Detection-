"""
Model Training Module.
This module implements several strategies to combat extreme class imbalance:
1. Baseline Learning (Standard RF)
2. Cost-Sensitive Learning (Class Weighting)
3. Synthetic Over-sampling (SMOTE)
4. Balanced Bagging (Undersampling Ensemble)
5. Gradient Boosting (XGBoost with weighted loss)
6. Unsupervised Outlier Detection (Isolation Forest)
"""

from sklearn.ensemble import RandomForestClassifier, IsolationForest
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTETomek
from imblearn.ensemble import BalancedBaggingClassifier
import pandas as pd
import joblib
from . import config

def train_baseline(X_train, y_train):
    """
    Trains a Standard Random Forest.
    Used as the control group to demonstrate the effect of class imbalance.
    """
    model = RandomForestClassifier(
        n_estimators=100, 
        random_state=config.RANDOM_STATE
    )
    model.fit(X_train, y_train)
    joblib.dump(model, config.BASELINE_MODEL_PATH)
    print(f"Baseline model saved to {config.BASELINE_MODEL_PATH}")
    return model

def train_cost_sensitive(X_train, y_train):
    """
    Trains a Cost-Sensitive Random Forest.
    We assign a high weight (500) to the minority class (Fraud).
    This forces the model's loss function to penalize missed frauds heavily.
    """
    model = RandomForestClassifier(
        n_estimators=200, 
        random_state=config.RANDOM_STATE,
        class_weight={0: 1, 1: 500} # Penalty Ratio 1:500
    )
    model.fit(X_train, y_train)
    joblib.dump(model, config.ADVANCED_MODEL_PATH)
    print(f"Cost-sensitive model saved to {config.ADVANCED_MODEL_PATH}")
    return model

def train_smote(X_train, y_train):
    """
    Trains a Random Forest after applying SMOTE (Synthetic Minority Over-sampling).
    This creates synthetic fraud instances by interpolating between existing ones.
    """
    print("Applying SMOTE Oversampling...")
    smote = SMOTE(random_state=config.RANDOM_STATE)
    X_res, y_res = smote.fit_resample(X_train, y_train)
    
    print(f"Resampled distribution (SMOTE): {pd.Series(y_res).value_counts().to_dict()}")
    
    model = RandomForestClassifier(
        n_estimators=100, 
        random_state=config.RANDOM_STATE
    )
    model.fit(X_res, y_res)
    
    smote_model_path = config.ADVANCED_MODEL_PATH.replace('cost_sensitive', 'smote')
    joblib.dump(model, smote_model_path)
    print(f"SMOTE-balanced model saved to {smote_model_path}")
    return model

from sklearn.model_selection import train_test_split

def train_xgboost(X_train, y_train, feature_names=None):
    """
    Trains a highly optimized XGBoost Classifier.
    
    Key Logic:
    1. uses scale_pos_weight to handle imbalance in the loss function.
    2. implements Early Stopping to prevent overfitting on the majority class.
    3. supports recursive retraining on 'important' features only.
    """
    if feature_names is not None:
        X_train = X_train[feature_names]
        print(f"Training on {len(feature_names)} selected features.")
    else:
        print("Training Initial XGBoost for Feature Selection...")

    # Internal split for validation-based early stopping
    X_t, X_v, y_t, y_v = train_test_split(
        X_train, y_train, test_size=0.15, 
        stratify=y_train, random_state=config.RANDOM_STATE
    )
    
    model = XGBClassifier(
        n_estimators=800,
        max_depth=10,
        learning_rate=0.02,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=520,      # Inverse of the fraud ratio
        random_state=config.RANDOM_STATE,
        eval_metric='logloss',
        early_stopping_rounds=100
    )
    
    model.fit(
        X_t, y_t,
        eval_set=[(X_v, y_v)],
        verbose=100
    )
    
    # Persistent storage logic
    suffix = "retrained" if feature_names is not None else "initial"
    xgb_path = config.ADVANCED_MODEL_PATH.replace('cost_sensitive', f'xgboost_{suffix}')
    joblib.dump(model, xgb_path)
    print(f"XGBoost ({suffix}) model saved to {xgb_path}")
    
    if feature_names is not None:
        final_path = config.ADVANCED_MODEL_PATH.replace('cost_sensitive', 'xgboost')
        joblib.dump(model, final_path)
        
    return model

def train_balanced_ensemble(X_train, y_train):
    """
    Trains a BalancedBaggingClassifier.
    This creates multiple subsets of the data where the majority class
    is randomly undersampled to match the minority class, ensuring
    each base learner (RF) sees a balanced world.
    """
    print("Training Balanced Bagging Ensemble...")
    model = BalancedBaggingClassifier(
        estimator=RandomForestClassifier(n_estimators=100, max_depth=10),
        sampling_strategy='auto',
        replacement=False,
        random_state=config.RANDOM_STATE
    )
    model.fit(X_train, y_train)
    
    ensemble_path = config.ADVANCED_MODEL_PATH.replace('cost_sensitive', 'balanced_ensemble')
    joblib.dump(model, ensemble_path)
    print(f"Balanced Ensemble model saved to {ensemble_path}")
    return model

def train_isolation_forest(X_train):
    """
    Trains an Isolation Forest (Unsupervised).
    Used to generate an 'anomaly_score' that detects how 'out-of-distribution'
    a specific transaction is compared to historical patterns.
    """
    print("Training Isolation Forest for anomaly signal generation...")
    model = IsolationForest(
        n_estimators=200,
        contamination=0.002,   # Expected fraud ratio
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train)
    
    if_path = config.ADVANCED_MODEL_PATH.replace('cost_sensitive', 'isolation_forest')
    joblib.dump(model, if_path)
    print(f"Isolation Forest saved to {if_path}")
    return model

def get_important_features(model, X, threshold=0.01):
    """
    Identifies features with high Gini Importance or Gain.
    Used to reduce noise in high-dimensional imbalanced datasets.
    """
    importances = pd.Series(model.feature_importances_, index=X.columns)
    important_features = importances[importances > threshold].index.tolist()
    print(f"Selected {len(important_features)} features with importance > {threshold}")
    return important_features
