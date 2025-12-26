import logging
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import PROCESSED_DATA_PATH, TARGET_SAFE, RANDOM_STATE

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_processed() -> pd.DataFrame:
    df = pd.read_csv(PROCESSED_DATA_PATH)
    logger.info(f"Loaded processed data: {df.shape}")
    return df


def make_splits(test_size: float = 0.2, val_size: float = 0.2):
    """Create train/val/test splits for the Safe/Unsafe task."""
    df = load_processed()

    X = df.drop(columns=[TARGET_SAFE])
    y = df[TARGET_SAFE]

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    val_ratio = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=val_ratio,
        random_state=RANDOM_STATE,
        stratify=y_train_val,
    )

    logger.info(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
    return X_train, X_val, X_test, y_train, y_val, y_test


if __name__ == "__main__":
    make_splits()
