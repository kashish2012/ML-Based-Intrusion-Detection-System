"""
predict.py
==========
Real-time prediction demo using the best trained model.
Simulates live network traffic classification.
"""

import sys
import numpy as np
import joblib
import logging

logger = logging.getLogger(__name__)

ATTACK_EMOJI = {
    "normal": "✅ [OK]    Normal Traffic",
    "dos":    "🚨 [ALERT] DoS Attack Detected",
    "probe":  "⚠️  [ALERT] Probe Attack Detected",
    "r2l":    "🔴 [ALERT] R2L Attack Detected",
    "u2r":    "🔴 [ALERT] U2R Attack Detected",
}


def predict_single(model, scaler, le, features: np.ndarray):
    """Predict class for a single traffic sample."""
    features = np.array(features).reshape(1, -1)
    features_scaled = scaler.transform(features)
    pred_idx = model.predict(features_scaled)[0]
    proba = model.predict_proba(features_scaled)[0]
    confidence = proba[pred_idx]
    label = le.inverse_transform([pred_idx])[0]
    return label, confidence


def run_realtime_demo(model, scaler, le, X_test, y_test, n_samples: int = 10):
    """Simulate real-time traffic classification on test samples."""
    print("\n" + "="*60)
    print("   REAL-TIME PREDICTION DEMO")
    print("="*60)
    print(f"  Classifying {n_samples} network connections...\n")

    indices = np.random.choice(len(X_test), n_samples, replace=False)

    for i, idx in enumerate(indices, 1):
        features = X_test[idx]
        # Inverse-scale for prediction (model takes raw scaled features)
        pred_label, conf = predict_single_prescaled(model, features, le)
        actual_label = le.inverse_transform([y_test[idx]])[0]
        status = ATTACK_EMOJI.get(pred_label, "❓ Unknown")
        match = "✓" if pred_label == actual_label else "✗"

        print(f"  [{i:02d}] {status:<40} | Confidence: {conf*100:.1f}%  |  Actual: {actual_label}  [{match}]")

    print()


def predict_single_prescaled(model, features_scaled: np.ndarray, le):
    """Predict using already-scaled features (from test set)."""
    features_scaled = np.array(features_scaled).reshape(1, -1)
    pred_idx = model.predict(features_scaled)[0]
    proba = model.predict_proba(features_scaled)[0]
    confidence = proba[pred_idx]
    label = le.inverse_transform([pred_idx])[0]
    return label, confidence


if __name__ == "__main__":
    sys.path.insert(0, ".")
    from src.preprocess import load_and_preprocess

    X_train, X_test, y_train, y_test, le, scaler = load_and_preprocess()
    model = joblib.load("models/random_forest.pkl")
    run_realtime_demo(model, scaler, le, X_test, y_test, n_samples=10)
