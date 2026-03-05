"""
Configuration settings for the UPI Fraud Detection project.
Centralizes all paths, hyperparameters, and model metadata.
"""
import os

# --- Path Management ---
# Root directory based on the location of this config file
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Data directories
DATA_RAW = os.path.join(BASE_DIR, 'data', 'raw')
DATA_PROCESSED = os.path.join(BASE_DIR, 'data', 'processed')

# Model and Output storage
MODELS_DIR = os.path.join(BASE_DIR, 'models')
OUTPUTS_DIR = os.path.join(BASE_DIR, 'outputs')

# --- Hyperparameters & Constants ---
RANDOM_STATE = 42       # Ensures reproducibility across builds
TEST_SIZE = 0.2         # 20% validation split
FRAUD_TARGET = 'fraud_flag'

# --- Persistent Model Paths ---
BASELINE_MODEL_PATH = os.path.join(MODELS_DIR, 'baseline_rf.pkl')
ADVANCED_MODEL_PATH = os.path.join(MODELS_DIR, 'cost_sensitive_rf.pkl')
