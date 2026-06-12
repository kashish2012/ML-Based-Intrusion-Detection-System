"""
preprocess.py
=============
Data loading and preprocessing for the IDS ML project.
Generates a synthetic NSL-KDD-like dataset if no real data is available.
"""

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import logging

logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("logs/ids.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ─── Feature names (NSL-KDD) ─────────────────────────────────────────────────
FEATURE_NAMES = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label"
]

PROTOCOLS   = ["tcp", "udp", "icmp"]
SERVICES    = ["http", "ftp", "smtp", "ssh", "dns", "ftp_data", "other"]
FLAGS       = ["SF", "S0", "REJ", "RSTO", "SH", "S1", "S2", "S3", "OTH"]
ATTACK_CATS = ["normal", "dos", "probe", "r2l", "u2r"]


def generate_synthetic_dataset(n_samples: int = 25000, save_path: str = "data/NSL_KDD_sample.csv") -> pd.DataFrame:
    """Generate a synthetic NSL-KDD-like dataset for demonstration."""
    np.random.seed(42)
    logger.info(f"Generating synthetic dataset with {n_samples} samples...")

    labels = np.random.choice(ATTACK_CATS, size=n_samples,
                               p=[0.60, 0.20, 0.10, 0.06, 0.04])

    rows = []
    for label in labels:
        if label == "normal":
            row = _normal_traffic()
        elif label == "dos":
            row = _dos_traffic()
        elif label == "probe":
            row = _probe_traffic()
        elif label == "r2l":
            row = _r2l_traffic()
        else:
            row = _u2r_traffic()
        row.append(label)
        rows.append(row)

    df = pd.DataFrame(rows, columns=FEATURE_NAMES)
    df.to_csv(save_path, index=False)
    logger.info(f"Dataset saved to {save_path} — shape: {df.shape}")
    return df


# ─── Traffic generators ───────────────────────────────────────────────────────

def _rand(lo, hi): return np.random.randint(lo, hi)
def _randf(lo, hi): return round(np.random.uniform(lo, hi), 4)
def _proto(): return np.random.choice(PROTOCOLS)
def _svc():   return np.random.choice(SERVICES)
def _flag():  return np.random.choice(FLAGS)

def _normal_traffic():
    return [_rand(0, 500), _proto(), _svc(), "SF",
            _rand(100, 5000), _rand(100, 3000),
            0, 0, 0, _rand(0, 5), 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            _rand(1, 100), _rand(1, 100),
            _randf(0, 0.1), _randf(0, 0.1), _randf(0, 0.1), _randf(0, 0.1),
            _randf(0.8, 1.0), _randf(0, 0.2), _randf(0, 0.1),
            _rand(1, 255), _rand(1, 255),
            _randf(0.8, 1.0), _randf(0, 0.2), _randf(0.5, 1.0), _randf(0, 0.1),
            _randf(0, 0.1), _randf(0, 0.1), _randf(0, 0.1), _randf(0, 0.1)]

def _dos_traffic():
    return [_rand(0, 5), _proto(), np.random.choice(["http","ftp","smtp"]), "S0",
            _rand(0, 1000), 0,
            0, _rand(0, 3), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            _rand(200, 511), _rand(200, 511),
            _randf(0.8, 1.0), _randf(0.8, 1.0), _randf(0, 0.1), _randf(0, 0.1),
            _randf(0, 0.1), _randf(0.9, 1.0), _randf(0, 0.05),
            _rand(200, 255), _rand(200, 255),
            _randf(0, 0.1), _randf(0.9, 1.0), _randf(0.9, 1.0), _randf(0, 0.05),
            _randf(0.8, 1.0), _randf(0.8, 1.0), _randf(0, 0.1), _randf(0, 0.1)]

def _probe_traffic():
    return [_rand(0, 50), "tcp", np.random.choice(SERVICES), np.random.choice(["REJ","S0","SF"]),
            _rand(0, 500), _rand(0, 200),
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            _rand(50, 200), _rand(1, 20),
            _randf(0, 0.2), _randf(0, 0.2), _randf(0.5, 1.0), _randf(0.5, 1.0),
            _randf(0, 0.3), _randf(0.7, 1.0), _randf(0.5, 1.0),
            _rand(100, 255), _rand(1, 50),
            _randf(0, 0.2), _randf(0.8, 1.0), _randf(0, 0.1), _randf(0.8, 1.0),
            _randf(0.5, 1.0), _randf(0.5, 1.0), _randf(0, 0.2), _randf(0, 0.2)]

def _r2l_traffic():
    return [_rand(100, 5000), "tcp", np.random.choice(["ftp","http","smtp"]), "SF",
            _rand(1000, 10000), _rand(100, 2000),
            0, 0, 0, _rand(5, 20), _rand(1, 5), 0, 0, 0, 0, 0,
            _rand(0, 5), 0, _rand(0, 3), 0, 0, 0,
            _rand(1, 50), _rand(1, 50),
            _randf(0, 0.1), _randf(0, 0.1), _randf(0, 0.1), _randf(0, 0.1),
            _randf(0.5, 1.0), _randf(0, 0.5), _randf(0, 0.1),
            _rand(1, 100), _rand(1, 100),
            _randf(0.5, 1.0), _randf(0, 0.5), _randf(0.5, 1.0), _randf(0, 0.1),
            _randf(0, 0.1), _randf(0, 0.1), _randf(0, 0.1), _randf(0, 0.1)]

def _u2r_traffic():
    return [_rand(50, 2000), "tcp", np.random.choice(["ftp","http","ssh"]), "SF",
            _rand(500, 8000), _rand(200, 3000),
            0, 0, 0, _rand(10, 50), _rand(0, 3), 1, _rand(1, 10), _rand(0, 2),
            _rand(0, 2), _rand(0, 5), _rand(0, 5), _rand(0, 3), _rand(0, 3), 0, 0, 0,
            _rand(1, 30), _rand(1, 30),
            _randf(0, 0.1), _randf(0, 0.1), _randf(0, 0.1), _randf(0, 0.1),
            _randf(0.5, 1.0), _randf(0, 0.5), _randf(0, 0.1),
            _rand(1, 50), _rand(1, 50),
            _randf(0.5, 1.0), _randf(0, 0.5), _randf(0.5, 1.0), _randf(0, 0.1),
            _randf(0, 0.1), _randf(0, 0.1), _randf(0, 0.1), _randf(0, 0.1)]


# ─── Preprocessing ────────────────────────────────────────────────────────────

def load_and_preprocess(filepath: str = "data/NSL_KDD_sample.csv"):
    """
    Load dataset, encode categoricals, scale numerics,
    and split into train/test sets.
    Returns X_train, X_test, y_train, y_test, label_encoder
    """
    if not os.path.exists(filepath):
        logger.info("Dataset not found — generating synthetic data...")
        generate_synthetic_dataset(save_path=filepath)

    df = pd.read_csv(filepath)
    logger.info(f"Dataset loaded — shape: {df.shape}")

    # Encode categorical columns
    cat_cols = ["protocol_type", "service", "flag"]
    le_cat = LabelEncoder()
    for col in cat_cols:
        df[col] = le_cat.fit_transform(df[col].astype(str))

    # Encode target label
    le_label = LabelEncoder()
    y = le_label.fit_transform(df["label"])
    X = df.drop("label", axis=1).values

    # Scale features
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    logger.info(f"Features: {X.shape[1]} | Classes: {len(le_label.classes_)}")
    logger.info(f"Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")
    logger.info(f"Classes: {list(le_label.classes_)}")

    return X_train, X_test, y_train, y_test, le_label, scaler


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, le, scaler = load_and_preprocess()
    print(f"\nPreprocessing complete. Train: {X_train.shape}, Test: {X_test.shape}")
