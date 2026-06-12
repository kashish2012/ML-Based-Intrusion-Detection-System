"""
main.py
=======
Main entry point for the IDS ML Project.
Runs the full pipeline: preprocess → train → evaluate → visualize → demo.
"""

import os
import sys
import logging
import numpy as np

# Ensure src/ is on the path
sys.path.insert(0, os.path.dirname(__file__))

# ─── Setup logging early ─────────────────────────────────────────────────────
os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("logs/ids.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ─── Imports ─────────────────────────────────────────────────────────────────
from src.preprocess import load_and_preprocess, FEATURE_NAMES
from src.train_models import train_all_models
from src.evaluate import evaluate_all_models
from src.predict import run_realtime_demo
from src.visualize import generate_all_plots


def print_banner():
    print("\n" + "="*60)
    print("   INTRUSION DETECTION SYSTEM - ML Based")
    print("   Cybersecurity Internship Project")
    print("="*60 + "\n")


def main():
    print_banner()

    # ── Step 1: Load & preprocess ──────────────────────────────────────────
    print("[STEP 1] Loading and preprocessing dataset...")
    X_train, X_test, y_train, y_test, le, scaler = load_and_preprocess()
    y_all = np.concatenate([y_train, y_test])

    # ── Step 2: Train models ───────────────────────────────────────────────
    print("\n[STEP 2] Training ML models...")
    models = train_all_models(X_train, y_train)

    # ── Step 3: Evaluate models ────────────────────────────────────────────
    print("\n[STEP 3] Evaluating models...")
    results = evaluate_all_models(models, X_test, y_test, label_names=le.classes_)

    # ── Step 4: Visualizations ─────────────────────────────────────────────
    print("\n[STEP 4] Generating visualizations...")
    generate_all_plots(
        models, results, X_test, y_test, y_all, le,
        feature_names=FEATURE_NAMES[:-1]
    )

    # ── Step 5: Real-time prediction demo ─────────────────────────────────
    print("\n[STEP 5] Running real-time prediction demo...")
    best_model = models["Random Forest"]
    run_realtime_demo(best_model, scaler, le, X_test, y_test, n_samples=10)

    # ── Summary ────────────────────────────────────────────────────────────
    print("="*60)
    print("  IDS PIPELINE COMPLETE!")
    print("="*60)
    print("  Reports  → reports/")
    print("  Models   → models/")
    print("  Logs     → logs/ids.log")
    print()

    # Best model summary
    best = max(results.values(), key=lambda r: r["accuracy"])
    print(f"  🏆 Best Model : {best['model']}")
    print(f"     Accuracy   : {best['accuracy']*100:.2f}%")
    print(f"     F1-Score   : {best['f1']*100:.2f}%")
    print()


if __name__ == "__main__":
    main()
