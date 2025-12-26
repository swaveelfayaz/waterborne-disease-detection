import os
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "water_potability.csv"   # change name if different
PROCESSED_DATA_PATH = DATA_DIR / "processed" / "water_quality_labeled.csv"

MODELS_DIR = BASE_DIR / "models"

# Random seed
RANDOM_STATE = 42

# Column names from Kaggle dataset (adjust if needed)
NUM_FEATURES_BASE = [
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity",
]

TARGET_SAFE = "Potability"  # 1 = safe, 0 = unsafe (from Kaggle) [web:20]
