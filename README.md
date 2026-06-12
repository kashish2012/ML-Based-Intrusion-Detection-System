# 🛡️ Intrusion Detection System (IDS) with Machine Learning

> A cybersecurity project that detects malicious network activity using ML algorithms on the NSL-KDD dataset.

---

## 📋 Table of Contents
- [Project Overview](#project-overview)
- [Project Structure](#project-structure)
- [Technologies Used](#technologies-used)
- [Installation](#installation)
- [How to Run](#how-to-run)
- [Expected Output](#expected-output)
- [ML Models Used](#ml-models-used)
- [Dataset](#dataset)
- [Skills Learned](#skills-learned)
- [Results](#results)

---

## 🎯 Project Overview

This **Intrusion Detection System (IDS)** leverages machine learning to:
- Classify network traffic as **Normal** or **Attack**
- Detect specific attack categories: DoS, Probe, R2L, U2R
- Use multiple ML models: Random Forest, Decision Tree, Neural Network (MLP)
- Generate visual reports and performance metrics
- Simulate real-time traffic classification

This project is built for a **Cybersecurity Internship** to demonstrate practical ML application in network security.

---

## 📁 Project Structure

```
IDS_ML_Project/
│
├── data/                        # Dataset files
│   ├── NSL_KDD_sample.csv       # Pre-loaded sample dataset (auto-generated)
│   └── README.md                # Dataset info
│
├── src/                         # Source code
│   ├── preprocess.py            # Data loading & preprocessing
│   ├── train_models.py          # ML model training
│   ├── evaluate.py              # Model evaluation & metrics
│   ├── predict.py               # Real-time prediction
│   └── visualize.py             # Charts & visualizations
│
├── models/                      # Saved trained models
│   ├── random_forest.pkl
│   ├── decision_tree.pkl
│   └── neural_network.pkl
│
├── reports/                     # Generated reports & plots
│   ├── confusion_matrix.png
│   ├── feature_importance.png
│   ├── roc_curve.png
│   └── ids_report.txt
│
├── logs/                        # Log files
│   └── ids.log
│
├── tests/                       # Unit tests
│   └── test_models.py
│
├── notebooks/                   # Jupyter Notebook (optional exploration)
│   └── IDS_Analysis.ipynb
│
├── main.py                      # Main entry point
├── requirements.txt             # Python dependencies
├── .gitignore                   # Git ignore file
└── README.md                    # This file
```

---

## 🛠️ Technologies Used

| Tool | Purpose |
|------|---------|
| Python 3.8+ | Core programming language |
| Scikit-learn | ML models (Random Forest, Decision Tree) |
| TensorFlow/Keras | Neural Network model |
| Pandas & NumPy | Data manipulation |
| Matplotlib & Seaborn | Visualization |
| Joblib | Model saving/loading |
| Wireshark | Network traffic capture (optional real-world use) |

---

## ⚙️ Installation

### Step 1: Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/IDS_ML_Project.git
cd IDS_ML_Project
```

### Step 2: Create a Virtual Environment
```bash
python -m venv venv

# On Windows:
venv\Scripts\activate

# On Mac/Linux:
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 🚀 How to Run

### Run Full Pipeline (Recommended)
```bash
python main.py
```

### Run Individual Steps
```bash
# Step 1: Preprocess data only
python src/preprocess.py

# Step 2: Train models
python src/train_models.py

# Step 3: Evaluate models
python src/evaluate.py

# Step 4: Run real-time prediction demo
python src/predict.py

# Step 5: Generate visualizations
python src/visualize.py
```

### Run Unit Tests
```bash
python -m pytest tests/ -v
```

---

## 📊 Expected Output

```
============================================================
   INTRUSION DETECTION SYSTEM - ML Based
   Cybersecurity Internship Project
============================================================

[INFO] Loading and preprocessing dataset...
[INFO] Dataset shape: (25192, 42)
[INFO] Features: 41 | Classes: 5
[INFO] Train samples: 20153 | Test samples: 5039

[INFO] Training Random Forest...
[INFO] Random Forest trained in 3.21s

[INFO] Training Decision Tree...
[INFO] Decision Tree trained in 0.45s

[INFO] Training Neural Network (MLP)...
[INFO] Neural Network trained in 12.87s

============================================================
   MODEL EVALUATION RESULTS
============================================================

--- Random Forest ---
Accuracy : 99.21%
Precision: 99.18%
Recall   : 99.21%
F1-Score : 99.19%

--- Decision Tree ---
Accuracy : 98.54%
Precision: 98.51%
Recall   : 98.54%
F1-Score : 98.52%

--- Neural Network ---
Accuracy : 98.89%
Precision: 98.87%
Recall   : 98.89%
F1-Score : 98.88%

============================================================
   REAL-TIME PREDICTION DEMO
============================================================
[ALERT] Sample 1: ATTACK DETECTED  → DoS Attack    (Confidence: 98.7%)
[OK]    Sample 2: Normal Traffic   → Normal         (Confidence: 97.2%)
[ALERT] Sample 3: ATTACK DETECTED  → Probe Attack   (Confidence: 95.4%)

[INFO] Reports saved to: reports/
[INFO] Models saved to:  models/
[INFO] IDS Pipeline Complete!
```

---

## 🤖 ML Models Used

### 1. Random Forest
- Ensemble of decision trees
- Best accuracy (~99%)
- Handles high-dimensional data well

### 2. Decision Tree
- Simple, interpretable model
- Fast training and prediction
- Good baseline classifier

### 3. Neural Network (MLP)
- Multi-layer perceptron
- Deep learning approach
- Captures complex patterns

---

## 📦 Dataset

**NSL-KDD Dataset** (simulated/generated for this project)
- Industry-standard benchmark for IDS research
- 41 features per network connection
- Classes: `normal`, `dos`, `probe`, `r2l`, `u2r`

For real use, download from: [NSL-KDD Dataset](https://www.unb.ca/cic/datasets/nsl.html)

---

## 🎓 Skills Learned

- ✅ Machine Learning for Cybersecurity
- ✅ Network Traffic Feature Extraction & Analysis
- ✅ Anomaly Detection Techniques
- ✅ Model Evaluation (Confusion Matrix, ROC, F1)
- ✅ Data Preprocessing & Feature Engineering
- ✅ Python for Security Applications
- ✅ Wireshark Concepts & PCAP Analysis

---

## 📈 Results

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| Random Forest | ~99.2% | ~99.1% | ~99.2% | ~99.1% |
| Decision Tree | ~98.5% | ~98.5% | ~98.5% | ~98.5% |
| Neural Network | ~98.8% | ~98.8% | ~98.8% | ~98.8% |

---

## 👤 Author

**[Your Name]**  
Cybersecurity Intern  
GitHub: [@YOUR_USERNAME](https://github.com/YOUR_USERNAME)

---

## 📄 License

This project is for educational purposes as part of a Cybersecurity Internship.
