import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .config import RAW_DATA_PATH, NUM_FEATURES_BASE, TARGET_SAFE

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load raw water potability data from CSV."""
    logger.info(f"Loading raw data from {path}")
    df = pd.read_csv(path)
    logger.info(f"Raw data shape: {df.shape}")
    return df


def basic_validation(df: pd.DataFrame) -> dict:
    """Check missing values, dtypes, and simple range issues."""
    report = {}

    # Missing values per column
    missing = df.isna().sum()
    report["missing"] = missing.to_dict()

    # Data types
    dtypes = df.dtypes.astype(str)
    report["dtypes"] = dtypes.to_dict()

    # Simple range checks for numeric features
    range_issues = {}
    # pH should be between 0 and 14
    if "ph" in df.columns:
        out_of_range_ph = df[(df["ph"] < 0) | (df["ph"] > 14)]
        range_issues["ph_out_of_range"] = int(out_of_range_ph.shape[0])

    # No negative values expected for other numeric features
    for col in NUM_FEATURES_BASE:
        if col in df.columns and col != "ph":
            negatives = df[df[col] < 0]
            range_issues[f"{col}_negatives"] = int(negatives.shape[0])

    report["range_issues"] = range_issues

    # Target presence
    report["has_target_safe"] = TARGET_SAFE in df.columns

    logger.info(f"Validation report: {report}")
    return report
