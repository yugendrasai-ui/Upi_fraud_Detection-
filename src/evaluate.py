"""
Model Evaluation and Visualization Module.
This module calculates robust metrics for imbalanced datasets:
1. PR-AUC (Precision-Recall Area Under Curve): Primary metric for imbalanced data.
2. ROC-AUC: Measures separability between classes.
3. Confusion Matrices: Visual representation of FN vs FP.
4. Multi-Threshold Comparison: Analyzing business trade-offs.
"""

from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, 
    precision_recall_curve, average_precision_score, roc_curve,
    precision_recall_fscore_support
)
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from . import config

def evaluate_model(model, X_test, y_test, model_name="Model", threshold=0.5):
    """
    Main evaluation routine. Calculates metrics and saves visualization plots.
    
    Args:
        model: Trained classifier.
        X_test: Test features.
        y_test: Actual labels.
        model_name: Identifier for filenames and logging.
        threshold: Decision boundary for classification (0.0 to 1.0).
    """
    # Calculate probabilities and apply custom threshold
    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs > threshold).astype(int)
    
    # Generate standard classification report
    report = classification_report(y_test, preds, zero_division=0)
    
    # Isolate metrics for the 'Fraud' (1) class specifically
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, preds, labels=[1], zero_division=0)
    
    # Calculate AUCs based on probabilities
    roc_auc = roc_auc_score(y_test, probs)
    pr_auc = average_precision_score(y_test, probs)

    print(f"\n--- {model_name} Metrics (Threshold: {threshold}) ---")
    print(f"ROC-AUC:           {roc_auc:.4f}")
    print(f"PR-AUC (Avg Prec): {pr_auc:.4f} (Focus on this for imbalanced data)")
    print(f"Precision (Fraud): {precision[0]:.4f}")
    print(f"Recall (Fraud):    {recall[0]:.4f}")
    print(f"F1-Score (Fraud):  {f1[0]:.4f}")
    
    cm = confusion_matrix(y_test, preds)
    print(f"Confusion Matrix:\n{cm}")
    
    # Diagnostic: Print where the model is identifying positives
    pos_idx = (preds == 1)
    if pos_idx.any():
        print(f"Total positive predictions: {pos_idx.sum()}")
        print(f"Sample positive prediction indices: {X_test.index[pos_idx][:5].tolist()}")
    else:
        print("Total positive predictions: 0")
    print("-------------------------------------------\n")

    # A. Feature Importance Plot (Intrinsic interpretability)
    if hasattr(model, 'feature_importances_'):
        importances = pd.Series(model.feature_importances_, index=X_test.columns)
        importances = importances.sort_values(ascending=False).head(15)
        plt.figure(figsize=(10,6))
        importances.plot(kind='barh', color='skyblue')
        plt.title(f'Top 15 Feature Importances - {model_name}')
        plt.tight_layout()
        plt.savefig(os.path.join(config.OUTPUTS_DIR, f'importance_{model_name}.png'))
        plt.close()

    # B. Export Metrics to Text File
    with open(os.path.join(config.OUTPUTS_DIR, f'metrics_{model_name}.txt'), 'w') as f:
        f.write(f"Threshold: {threshold}\n")
        f.write(f"ROC-AUC: {roc_auc:.4f}\n")
        f.write(f"PR-AUC: {pr_auc:.4f}\n")
        f.write(report)
        f.write(f"\nFraud Class Metrics:\nPrecision: {precision[0]}\nRecall: {recall[0]}\nF1: {f1[0]}")
    
    # C. Heatmap Confusion Matrix
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'Confusion Matrix - {model_name}')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.savefig(os.path.join(config.OUTPUTS_DIR, f'cm_{model_name}.png'))
    plt.close()

    # D. Precision-Recall Curve (Crucial for high-skew datasets)
    precision_pts, recall_pts, _ = precision_recall_curve(y_test, probs)
    plt.figure(figsize=(8,6))
    plt.plot(recall_pts, precision_pts, label=f'PR-AUC={pr_auc:.4f}', color='teal')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title(f'Precision-Recall Curve - {model_name}')
    plt.legend()
    plt.savefig(os.path.join(config.OUTPUTS_DIR, f'pr_{model_name}.png'))
    plt.close()

    # E. Receiver Operating Characteristic (ROC) Curve
    fpr, tpr, _ = roc_curve(y_test, probs)
    plt.figure(figsize=(8,6))
    plt.plot(fpr, tpr, label=f'ROC-AUC={roc_auc:.4f}', color='darkorange')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve - {model_name}')
    plt.legend()
    plt.savefig(os.path.join(config.OUTPUTS_DIR, f'roc_{model_name}.png'))
    plt.close()

def evaluate_multi_threshold(model, X_test, y_test, thresholds=[0.02, 0.05, 0.08, 0.10]):
    """
    Compares model behavior across different decision boundaries.
    Helps stakeholders choose between 'Catching all Fraud' vs 'Reducing False Alarms'.
    """
    from sklearn.metrics import precision_score, recall_score, f1_score
    
    results = []
    probs = model.predict_proba(X_test)[:, 1]
    
    print("\n" + "="*60)
    print(f"{'Threshold':<12} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10}")
    print("-" * 60)
    
    for t in thresholds:
        preds = (probs > t).astype(int)
        p = precision_score(y_test, preds, labels=[1], zero_division=0)
        r = recall_score(y_test, preds, labels=[1], zero_division=0)
        f = f1_score(y_test, preds, labels=[1], zero_division=0)
        
        results.append({'Threshold': t, 'Precision': p, 'Recall': r, 'F1': f})
        print(f"{t:<12.2f} | {p:<10.4f} | {r:<10.4f} | {f:<10.4f}")
    
    print("="*60 + "\n")
    
    # Export threshold sweep results to CSV
    pd.DataFrame(results).to_csv(os.path.join(config.OUTPUTS_DIR, 'threshold_comparison.csv'), index=False)
    
    # Produce visualization plots for the most effective threshold (e.g. 0.1)
    evaluate_model(model, X_test, y_test, model_name="XGBoost_Final", threshold=0.10)
