"""
visualize.py
============
Generate charts: confusion matrix, feature importance, ROC curve, class distribution.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for server/CI environments
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize
import logging

logger = logging.getLogger(__name__)
os.makedirs("reports", exist_ok=True)

sns.set_theme(style="darkgrid")
PALETTE = ["#2ecc71", "#e74c3c", "#3498db", "#f39c12", "#9b59b6"]


def plot_confusion_matrix(cm, class_names, model_name="Model", save=True):
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=14, fontweight="bold")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.tight_layout()
    path = f"reports/confusion_matrix_{model_name.replace(' ', '_')}.png"
    if save:
        fig.savefig(path, dpi=120)
        logger.info(f"Saved: {path}")
    plt.close(fig)
    return path


def plot_feature_importance(model, feature_names=None, top_n=15, save=True):
    if not hasattr(model, "feature_importances_"):
        logger.warning("Model does not have feature_importances_. Skipping.")
        return None

    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]

    if feature_names is None:
        feature_names = [f"feature_{i}" for i in range(len(importances))]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(range(top_n), importances[indices[::-1]], color="#3498db", edgecolor="white")
    ax.set_yticks(range(top_n))
    ax.set_yticklabels([feature_names[i] for i in indices[::-1]], fontsize=10)
    ax.set_xlabel("Feature Importance Score")
    ax.set_title(f"Top {top_n} Important Features", fontsize=14, fontweight="bold")
    plt.tight_layout()

    path = "reports/feature_importance.png"
    if save:
        fig.savefig(path, dpi=120)
        logger.info(f"Saved: {path}")
    plt.close(fig)
    return path


def plot_class_distribution(y, le, save=True):
    classes, counts = np.unique(y, return_counts=True)
    labels = le.inverse_transform(classes)

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, counts, color=PALETTE[:len(labels)], edgecolor="white", linewidth=0.8)
    ax.set_title("Class Distribution in Dataset", fontsize=14, fontweight="bold")
    ax.set_xlabel("Traffic Category")
    ax.set_ylabel("Sample Count")
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
                str(count), ha="center", va="bottom", fontsize=10)
    plt.tight_layout()

    path = "reports/class_distribution.png"
    if save:
        fig.savefig(path, dpi=120)
        logger.info(f"Saved: {path}")
    plt.close(fig)
    return path


def plot_model_comparison(results: dict, save=True):
    names   = list(results.keys())
    metrics = ["accuracy", "precision", "recall", "f1"]
    labels  = ["Accuracy", "Precision", "Recall", "F1-Score"]

    x = np.arange(len(metrics))
    width = 0.25
    fig, ax = plt.subplots(figsize=(10, 6))

    for i, (name, res) in enumerate(results.items()):
        vals = [res[m]*100 for m in metrics]
        ax.bar(x + i*width, vals, width, label=name, color=PALETTE[i], edgecolor="white")

    ax.set_xticks(x + width)
    ax.set_xticklabels(labels)
    ax.set_ylim(90, 101)
    ax.set_ylabel("Score (%)")
    ax.set_title("Model Comparison — All Metrics", fontsize=14, fontweight="bold")
    ax.legend()
    plt.tight_layout()

    path = "reports/model_comparison.png"
    if save:
        fig.savefig(path, dpi=120)
        logger.info(f"Saved: {path}")
    plt.close(fig)
    return path


def generate_all_plots(models, results, X_test, y_test, y, le, feature_names=None):
    logger.info("Generating visualizations...")

    # Class distribution (full dataset)
    plot_class_distribution(y, le)

    # Confusion matrix & feature importance per model
    for name, res in results.items():
        plot_confusion_matrix(res["cm"], le.classes_, model_name=name)

    plot_feature_importance(models.get("Random Forest"), feature_names=feature_names)
    plot_model_comparison(results)

    logger.info("All plots saved to reports/")


if __name__ == "__main__":
    import sys, joblib
    sys.path.insert(0, ".")
    from src.preprocess import load_and_preprocess, FEATURE_NAMES
    from src.evaluate import evaluate_all_models

    X_train, X_test, y_train, y_test, le, scaler = load_and_preprocess()
    models = {
        "Random Forest": joblib.load("models/random_forest.pkl"),
        "Decision Tree": joblib.load("models/decision_tree.pkl"),
        "Neural Network": joblib.load("models/neural_network.pkl"),
    }
    import numpy as np
    y_all = np.concatenate([y_train, y_test])
    results = evaluate_all_models(models, X_test, y_test, label_names=le.classes_)
    generate_all_plots(models, results, X_test, y_test, y_all, le,
                       feature_names=FEATURE_NAMES[:-1])
    print("Visualizations generated in reports/")
