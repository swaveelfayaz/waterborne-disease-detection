import logging
import numpy as np
import pandas as pd

from .config import (
    RAW_DATA_PATH,
    PROCESSED_DATA_PATH,
    NUM_FEATURES_BASE,
    TARGET_SAFE,
)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def add_synthetic_features(df: pd.DataFrame, random_state: int = 42) -> pd.DataFrame:
    """Add realistic synthetic columns: temperature, water_source_type, bacteria_ecoli, disease_risk."""
    rng = np.random.default_rng(random_state)

    n = len(df)

    # Temperature in °C (mostly 20–35)
    temperature = rng.normal(loc=27, scale=3, size=n)
    df["temperature"] = temperature

    # Water source type
    source_types = np.array(["Groundwater", "River", "Lake", "Municipal", "Well"])
    df["water_source_type"] = rng.choice(source_types, size=n)

    # Bacteria (E.coli count, CFU/100mL) – higher for unsafe water
    bacteria_base = rng.gamma(shape=2.0, scale=50.0, size=n)  # skewed
    # Increase bacteria where water is unsafe (Potability == 0)
    unsafe_mask = df[TARGET_SAFE] == 0
    bacteria_base[unsafe_mask] = bacteria_base[unsafe_mask] * rng.uniform(2.0, 4.0, unsafe_mask.sum())
    df["bacteria_ecoli"] = bacteria_base

    # Disease risk label
    disease_risk = []
    for is_safe, turb, bac in zip(df[TARGET_SAFE], df["Turbidity"], df["bacteria_ecoli"]):
        if is_safe == 1:
            disease_risk.append("None")
        else:
            # Higher turbidity + bacteria -> higher risk
            if turb > df["Turbidity"].median() and bac > np.percentile(df["bacteria_ecoli"], 60):
                disease_risk.append(rng.choice(["Typhoid", "Cholera", "Diarrhea"]))
            else:
                disease_risk.append(rng.choice(["Diarrhea", "None"], p=[0.7, 0.3]))
    df["disease_risk"] = disease_risk

    return df


def clean_and_save(
    raw_path=RAW_DATA_PATH,
    processed_path=PROCESSED_DATA_PATH,
) -> pd.DataFrame:
    """Load raw data, handle missing values simply, add synthetic features, and save processed CSV."""
    logger.info(f"Loading raw data from {raw_path}")
    df = pd.read_csv(raw_path)

    logger.info(f"Initial shape: {df.shape}")

    # Simple missing handling: fill numeric columns with median
    for col in NUM_FEATURES_BASE:
        if col in df.columns:
            median_value = df[col].median()
            df[col] = df[col].fillna(median_value)

    # Drop rows where target is missing, if any
    df = df.dropna(subset=[TARGET_SAFE])
    df[TARGET_SAFE] = df[TARGET_SAFE].astype(int)

    logger.info("Missing values handled with median imputation for numeric features.")

    # Add synthetic features
    df = add_synthetic_features(df)

    logger.info(f"Final processed shape (with synthetic features): {df.shape}")

    # Save processed dataset
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(processed_path, index=False)
    logger.info(f"Processed data saved to {processed_path}")

    return df



if __name__ == "__main__":
    # Run cleaning and save processed dataset
    clean_and_save()
