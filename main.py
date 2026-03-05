"""
Main Entry Point for the UPI Fraud Detection Pipeline.
This script orchestrates the end-to-end Machine Learning workflow:
1. Data Ingestion
2. Preprocessing & Cleaning
3. Behavioral Feature Engineering
4. Train/Test Splitting (Stratified)
5. K-Fold Target Encoding (Prevention of Data Leakage)
6. Unsupervised Anomaly Scoring (Isolation Forest)
7. Supervised Model Training & Evaluation
"""

from src import config, data_loader, preprocess, feature_engineering, train, evaluate
from sklearn.model_selection import train_test_split
import pandas as pd

def run_pipeline():
    """
    Executes the complete machine learning pipeline.
    Saves models to 'models/' and evaluation outputs to 'outputs/'.
    """
    print("Starting UPI Fraud Detection Pipeline...")
    
    # 1. Load Data: From CSV specified in config
    try:
        df = data_loader.load_raw_data()
    except Exception as e:
        print(f"Error: {e}. Please ensure the dataset is in data/raw/")
        return

    # 2. Preprocess: Standardize columns and handle missing values
    df = preprocess.clean_data(df)
    
    # 3. Feature Engineering (Phase 1: Behavioral Profiling)
    # Generates velocity, temporal, and user-behavioral features
    df = feature_engineering.create_behavioral_features(df)
    
    # 4. Prepare for training & Split
    # CRITICAL: We split BEFORE target encoding to prevent data leakage from test to train.
    cols_to_drop = ['timestamp', 'transaction id', 'sender_name', 'receiver_name', 'profile_id']
    X = df.drop(columns=cols_to_drop + [config.FRAUD_TARGET], errors='ignore')
    y = df[config.FRAUD_TARGET]
    
    # Use Stratified split to maintain low fraud ratio in both sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, 
        random_state=config.RANDOM_STATE,
        stratify=y
    )

    # --- Stage 6: Target Encoding (Leakage Avoidance Mapping) ---
    print("\n--- Applying K-Fold Target Encoding ---")
    # Categorical columns that require mapping to target risk
    categorical_cols = [
        'transaction type', 'merchant_category', 'sender_state', 
        'sender_bank', 'receiver_bank', 'device_type', 'network_type',
        'transaction_status', 'day_of_week', 'sender_age_group', 'receiver_age_group'
    ]
    
    # Create training temporary frame for target encoding derivation
    train_temp = pd.concat([X_train, y_train], axis=1)
    X_train_enc, X_test_enc = preprocess.target_encode_kfold(
        train_temp, X_test, 
        categorical_cols=categorical_cols, 
        target_col=config.FRAUD_TARGET
    )
    
    # Finalize feature sets by dropping raw categorical columns
    X_train = X_train_enc.drop(columns=categorical_cols + [config.FRAUD_TARGET], errors='ignore')
    X_test = X_test_enc.drop(columns=categorical_cols, errors='ignore')
    
    # --- Stage 4: Anomaly Detection Signal (Ensemble Hybridization) ---
    # Training an unsupervised agent to provide a 'surprise' score to the supervised model
    print("\n--- Generating Anomaly Detection Signal ---")
    model_if = train.train_isolation_forest(X_train)
    X_train['anomaly_score'] = model_if.decision_function(X_train)
    X_test['anomaly_score'] = model_if.decision_function(X_test)
    print("Added 'anomaly_score' feature.")

    print(f"Training set distribution: {y_train.value_counts().to_dict()}")
    print(f"Features in use: {list(X_train.columns)}")

    # 5. Train & Evaluate Baseline: Standard Random Forest
    print("\n--- Training Baseline Model ---")
    model_bl = train.train_baseline(X_train, y_train)
    evaluate.evaluate_model(model_bl, X_test, y_test, model_name="Baseline_RF")

    # 6. Train & Evaluate Cost-Sensitive: Biased towards Minority (Fraud)
    print("\n--- Training Cost-Sensitive Model ---")
    model_cs = train.train_cost_sensitive(X_train, y_train)
    evaluate.evaluate_model(model_cs, X_test, y_test, model_name="Cost_Sensitive_RF")

    # 7. Train & Evaluate SMOTE: Synthetic Oversampling
    print("\n--- Training SMOTE Model ---")
    model_sm = train.train_smote(X_train, y_train)
    evaluate.evaluate_model(model_sm, X_test, y_test, model_name="SMOTE_RF")

    # 7.5 Train & Evaluate Balanced Ensemble: Dynamic Undersampling
    print("\n--- Training Balanced Ensemble Model ---")
    model_ens = train.train_balanced_ensemble(X_train, y_train)
    evaluate.evaluate_model(model_ens, X_test, y_test, model_name="Balanced_Ensemble")

    # 8. Train & Evaluate XGBoost (Stage 1: Feature Importance Selection)
    print("\n--- Training XGBoost (Stage 1: Feature Selection) ---")
    model_xgb_init = train.train_xgboost(X_train, y_train)
    important_features = train.get_important_features(model_xgb_init, X_train)
    
    # 9. Train & Evaluate XGBoost (Stage 2: Final Model Retraining)
    print("\n--- Training XGBoost (Stage 2: Retrained on Important Features) ---")
    model_xgb_final = train.train_xgboost(X_train, y_train, feature_names=important_features)
    
    # Evaluate at multiple decision thresholds to find optimal business impact
    evaluate.evaluate_multi_threshold(model_xgb_final, X_test[important_features], y_test)

    print("\nPipeline Execution Complete. Check outputs/ for comparison results.")

if __name__ == "__main__":
    run_pipeline()
