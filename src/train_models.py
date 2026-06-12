"""
train_models.py
===============
Train and save ML models: Random Forest, Decision Tree, Neural Network (MLP).
"""

import os
import time
import joblib
import numpy as np
import logging

from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier

logger = logging.getLogger(__name__)
os.makedirs("models", exist_ok=True)


def train_random_forest(X_train, y_train):
    logger.info("Training Random Forest...")
    start = time.time()
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    elapsed = round(time.time() - start, 2)
    logger.info(f"Random Forest trained in {elapsed}s")
    joblib.dump(model, "models/random_forest.pkl")
    logger.info("Model saved: models/random_forest.pkl")
    return model


def train_decision_tree(X_train, y_train):
    logger.info("Training Decision Tree...")
    start = time.time()
    model = DecisionTreeClassifier(
        max_depth=15,
        min_samples_split=5,
        random_state=42
    )
    model.fit(X_train, y_train)
    elapsed = round(time.time() - start, 2)
    logger.info(f"Decision Tree trained in {elapsed}s")
    joblib.dump(model, "models/decision_tree.pkl")
    logger.info("Model saved: models/decision_tree.pkl")
    return model


def train_neural_network(X_train, y_train):
    logger.info("Training Neural Network (MLP)...")
    start = time.time()
    model = MLPClassifier(
        hidden_layer_sizes=(128, 64, 32),
        activation="relu",
        solver="adam",
        max_iter=200,
        random_state=42,
        early_stopping=True,
        validation_fraction=0.1,
        verbose=False
    )
    model.fit(X_train, y_train)
    elapsed = round(time.time() - start, 2)
    logger.info(f"Neural Network trained in {elapsed}s")
    joblib.dump(model, "models/neural_network.pkl")
    logger.info("Model saved: models/neural_network.pkl")
    return model


def train_all_models(X_train, y_train):
    """Train all models and return as a dict."""
    models = {
        "Random Forest":   train_random_forest(X_train, y_train),
        "Decision Tree":   train_decision_tree(X_train, y_train),
        "Neural Network":  train_neural_network(X_train, y_train),
    }
    logger.info("All models trained and saved.")
    return models


if __name__ == "__main__":
    from preprocess import load_and_preprocess
    X_train, X_test, y_train, y_test, le, scaler = load_and_preprocess()
    models = train_all_models(X_train, y_train)
    print("\nModels trained:", list(models.keys()))
