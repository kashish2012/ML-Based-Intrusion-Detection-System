"""
test_models.py
==============
Unit tests for the IDS ML pipeline.
Run with: python -m pytest tests/ -v
"""

import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# ─── Preprocess tests ─────────────────────────────────────────────────────────

def test_dataset_generation():
    from src.preprocess import generate_synthetic_dataset
    df = generate_synthetic_dataset(n_samples=500, save_path="data/test_sample.csv")
    assert df.shape[0] == 500
    assert "label" in df.columns
    os.remove("data/test_sample.csv")


def test_preprocessing_shapes():
    from src.preprocess import load_and_preprocess
    X_train, X_test, y_train, y_test, le, scaler = load_and_preprocess()
    assert X_train.shape[0] > 0
    assert X_test.shape[0] > 0
    assert X_train.shape[1] == X_test.shape[1]
    assert len(y_train) == X_train.shape[0]
    assert len(y_test) == X_test.shape[0]


def test_label_encoder_classes():
    from src.preprocess import load_and_preprocess
    _, _, _, _, le, _ = load_and_preprocess()
    expected = {"dos", "normal", "probe", "r2l", "u2r"}
    assert expected == set(le.classes_)


# ─── Model training tests ─────────────────────────────────────────────────────

def test_random_forest_trains():
    from src.preprocess import load_and_preprocess
    from src.train_models import train_random_forest
    X_train, _, y_train, _, _, _ = load_and_preprocess()
    model = train_random_forest(X_train[:500], y_train[:500])
    assert hasattr(model, "predict")


def test_decision_tree_trains():
    from src.preprocess import load_and_preprocess
    from src.train_models import train_decision_tree
    X_train, _, y_train, _, _, _ = load_and_preprocess()
    model = train_decision_tree(X_train[:500], y_train[:500])
    assert hasattr(model, "predict")


def test_neural_network_trains():
    from src.preprocess import load_and_preprocess
    from src.train_models import train_neural_network
    X_train, _, y_train, _, _, _ = load_and_preprocess()
    model = train_neural_network(X_train[:500], y_train[:500])
    assert hasattr(model, "predict")


# ─── Prediction tests ─────────────────────────────────────────────────────────

def test_prediction_output_shape():
    from src.preprocess import load_and_preprocess
    from src.train_models import train_random_forest
    X_train, X_test, y_train, y_test, le, _ = load_and_preprocess()
    model = train_random_forest(X_train[:500], y_train[:500])
    preds = model.predict(X_test[:10])
    assert len(preds) == 10


def test_prediction_classes_valid():
    from src.preprocess import load_and_preprocess
    from src.train_models import train_random_forest
    X_train, X_test, y_train, y_test, le, _ = load_and_preprocess()
    model = train_random_forest(X_train[:500], y_train[:500])
    preds = model.predict(X_test[:20])
    n_classes = len(le.classes_)
    assert all(0 <= p < n_classes for p in preds)


# ─── Evaluation tests ─────────────────────────────────────────────────────────

def test_evaluate_returns_metrics():
    from src.preprocess import load_and_preprocess
    from src.train_models import train_random_forest
    from src.evaluate import evaluate_model
    X_train, X_test, y_train, y_test, le, _ = load_and_preprocess()
    model = train_random_forest(X_train[:500], y_train[:500])
    result = evaluate_model(model, X_test[:100], y_test[:100], "Test RF")
    for key in ["accuracy", "precision", "recall", "f1"]:
        assert key in result
        assert 0.0 <= result[key] <= 1.0
