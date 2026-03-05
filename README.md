# Machine Learning Based UPI Fraud Detection

A research-driven project to detect fraudulent transactions in the Indian UPI ecosystem using Behavioral Features, Anomaly Detection signals, and Cost-Sensitive Ensemble Learning.

## 🚀 Overview
This project addresses the challenge of extreme class imbalance (0.2% fraud) in digital payment streams. It implements a hybrid pipeline that combines unsupervised anomaly detection with supervised classification to identify evolving fraud patterns.

## 🛠 Project Structure
- `src/`: Core pipeline implementation.
  - `feature_engineering.py`: Behavioral velocity and temporal profiling.
  - `preprocess.py`: K-Fold Target Encoding to prevent leakage.
  - `train.py`: Implementation of 5+ balanced models.
- `models/`: Persistent storage for trained models (.pkl).
- `outputs/`: Evaluation metrics, PR/ROC curves, and feature importance plots.
- `notebooks/`: Exploratory Data Analysis (EDA).

## 🧠 Approach & Features
### 1. Behavioral Feature Engineering
- **Transaction Velocity**: Counts per profile per hour to detect automated attacks.
- **Spending Z-Scores**: Deviation from average transaction amounts per user.
- **Cyclical Time**: Encoding time using Sin/Cos transforms.
- **Merchant Risk**: Frequency-based risk scoring for categories.

### 2. Hybrid Methodology
- **Anomly Injection**: Uses an **Isolation Forest** to generate an `anomaly_score` for every transaction, passed as a feature to supervised models.
- **Leakage Prevention**: Uses **K-Fold Target Encoding** for high-cardinality features like Bank and State.

### 3. Balanced Learning
- **Cost-Sensitive RF**: Penalizing fraud errors with a 1:500 weight.
- **Balanced Bagging**: Undersampling the majority class within ensemble bootstraps.
- **SMOTE/SMOTETomek**: Synthetic oversampling techniques.
- **XGBoost**: Optimized with `scale_pos_weight` and recursive feature selection.

## 📊 Result Summary
| Model | ROC-AUC | Recall (Fraud) | F1-Score |
| :--- | :--- | :--- | :--- |
| Baseline RF | 0.4700 | 0.00 | 0.00 |
| Balanced Ensemble | 0.4465 | **0.156** | 0.0028 |
| XGBoost (Final) | **0.4749** | 0.02 | **0.0090** |

## 📦 Setup & Execution
1. **Dataset**: Place `upi_transactions_2024.csv` in `data/raw/`.
2. **Environment**: `.\venv_fresh\Scripts\activate`
3. **Install**: `pip install -r requirements.txt`
4. **Run Pipeline**: `python main.py`

## 📖 Research Documentation
Detailed reports and presentation materials are located in the project's brain directory:
- [Research Report](file:///C:/Users/HP%20X-360%201030%20G2/.gemini/antigravity/brain/fe140c00-83b0-4dda-b58a-8e2b8038ac59/report_content.md)
