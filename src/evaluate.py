"""
evaluate.py
===========
Evaluate trained models and print classification reports.
"""

import os
import logging
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix
)

logger = logging.getLogger(__name__)
os.makedirs("reports", exist_ok=True)


def evaluate_model(model, X_test, y_test, model_name: str, label_names=None):
    """Evaluate a single model and print metrics."""
    y_pred = model.predict(X_test)

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec  = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1   = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    print(f"\n{'─'*40}")
    print(f"  {model_name}")
    print(f"{'─'*40}")
    print(f"  Accuracy : {acc*100:.2f}%")
    print(f"  Precision: {prec*100:.2f}%")
    print(f"  Recall   : {rec*100:.2f}%")
    print(f"  F1-Score : {f1*100:.2f}%")

    if label_names is not None:
        print("\n  Detailed Classification Report:")
        print(classification_report(y_test, y_pred, target_names=label_names, zero_division=0))

    return {
        "model": model_name,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "y_pred": y_pred,
        "cm": confusion_matrix(y_test, y_pred)
    }


def evaluate_all_models(models: dict, X_test, y_test, label_names=None):
    """Evaluate all models and save summary report."""
    print("\n" + "="*60)
    print("   MODEL EVALUATION RESULTS")
    print("="*60)

    results = {}
    for name, model in models.items():
        results[name] = evaluate_model(model, X_test, y_test, name, label_names)

    # Save text report
    with open("reports/ids_report.txt", "w") as f:
        f.write("IDS MODEL EVALUATION REPORT\n")
        f.write("="*40 + "\n\n")
        for name, r in results.items():
            f.write(f"Model: {name}\n")
            f.write(f"  Accuracy : {r['accuracy']*100:.2f}%\n")
            f.write(f"  Precision: {r['precision']*100:.2f}%\n")
            f.write(f"  Recall   : {r['recall']*100:.2f}%\n")
            f.write(f"  F1-Score : {r['f1']*100:.2f}%\n\n")

    logger.info("Evaluation report saved to reports/ids_report.txt")
    return results


if __name__ == "__main__":
    import sys, joblib
    sys.path.insert(0, ".")
    from src.preprocess import load_and_preprocess

    X_train, X_test, y_train, y_test, le, scaler = load_and_preprocess()
    models = {
        "Random Forest": joblib.load("models/random_forest.pkl"),
        "Decision Tree": joblib.load("models/decision_tree.pkl"),
        "Neural Network": joblib.load("models/neural_network.pkl"),
    }
    evaluate_all_models(models, X_test, y_test, label_names=le.classes_)
