import logging
from typing import Dict, Any

import joblib
import numpy as np
import pandas as pd

from .config import MODELS_DIR

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class WaterQualityPredictor:
    def __init__(self, model_name: str = "safe_unsafe_rf.pkl"):
        model_path = MODELS_DIR / model_name
        logger.info(f"Loading model from {model_path}")
        self.model = joblib.load(model_path)

        # required input fields
        self.required_numeric = [
            "ph",
            "Hardness",
            "Solids",
            "Chloramines",
            "Sulfate",
            "Conductivity",
            "Organic_carbon",
            "Trihalomethanes",
            "Turbidity",
            "temperature",
            "bacteria_ecoli",
        ]
        self.required_categorical = ["water_source_type"]

        # extra columns expected by the preprocessor but not provided by user
        self.extra_columns = ["disease_risk"]

        # decision threshold for classifying as Safe
        self.threshold = 0.4  # you can adjust to 0.4 / 0.3 if you want less conservative behaviour

    def validate_input(self, data: Dict[str, Any]) -> Dict[str, Any]:
        for col in self.required_numeric + self.required_categorical:
            if col not in data:
                raise ValueError(f"Missing required field: {col}")

        clean = {}

        # numeric checks
        for col in self.required_numeric:
            try:
                val = float(data[col])
            except Exception:
                raise ValueError(f"{col} must be a numeric value")

            if col == "ph" and not (0 <= val <= 14):
                raise ValueError("pH must be between 0 and 14")
            if val < 0:
                raise ValueError(f"{col} cannot be negative")

            clean[col] = val

        # categorical
        src = str(data["water_source_type"])
        if src.strip() == "":
            raise ValueError("water_source_type cannot be empty")
        clean["water_source_type"] = src

        return clean

    def predict(self, data: Dict[str, Any]) -> Dict[str, Any]:
        clean_data = self.validate_input(data)

        df = pd.DataFrame([clean_data])

        # Add missing non-input columns expected by the preprocessor
        for col in self.extra_columns:
            if col not in df.columns:
                df[col] = "None"  # dummy value

        proba = self.model.predict_proba(df)[0]
        prob_unsafe = float(proba[0])
        prob_safe = float(proba[1])

        # Explicit decision rule
        safe_label = "Safe" if prob_safe >= self.threshold else "Unsafe"

        return {
            "safe_label": safe_label,
            "prob_safe": prob_safe,
            "prob_unsafe": prob_unsafe,
        }
