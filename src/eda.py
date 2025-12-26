import logging

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .config import PROCESSED_DATA_PATH

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def run_eda():
    df = pd.read_csv(PROCESSED_DATA_PATH)
    logger.info(f"Data shape: {df.shape}")
    logger.info(df.dtypes)

    # Basic stats
    desc = df.describe()
    logger.info("Summary statistics:")
    logger.info(desc.to_string())

    # Correlation heatmap (numeric only)
    numeric_cols = df.select_dtypes(include=["float64", "int64"]).columns
    corr = df[numeric_cols].corr()

    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, annot=False, cmap="coolwarm")
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig("reports/figures/correlation_heatmap.png")
    plt.close()

    # Distribution of Potability (Safe/Unsafe)
    plt.figure()
    df["Potability"].value_counts().plot(kind="bar")
    plt.title("Class distribution (Potability)")
    plt.xlabel("Potability (0=Unsafe,1=Safe)")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig("reports/figures/class_distribution.png")
    plt.close()

    logger.info("EDA plots saved in reports/figures/")


if __name__ == "__main__":
    run_eda()
