Water-Borne Disease Detection (Water Potability)
This project is an end‑to‑end machine learning pipeline in Python to predict whether drinking water is Safe or Unsafe based on its quality parameters. It demonstrates professional ML engineering practices: data cleaning, feature engineering, model training, evaluation, and a Streamlit web app for real‑time predictions.​

1. Project overview
Input: physicochemical water parameters (pH, hardness, solids, sulfate, turbidity, etc.) and synthetic features (temperature, bacteria, water source type).​

Output: classification of water as Safe or Unsafe with probabilities.

Tech stack: Python, scikit‑learn, XGBoost, pandas, Streamlit, joblib.​

Environment: developed and tested in VS Code with a virtual environment.

2. Dataset
Base dataset: Kaggle – Water Potability / Water Quality (physicochemical parameters + potability label).​

File used: data/raw/water_potability.csv.

Target:

Potability (1 = safe, 0 = unsafe).

Added synthetic features:

temperature (°C)

water_source_type (Groundwater, River, Lake, Municipal, Well)

bacteria_ecoli (approximate E.coli count)

disease_risk (Typhoid, Cholera, Diarrhea, None – derived from unsafe samples)

Processed dataset is saved as: data/processed/water_quality_labeled.csv.

3. Project structure
text
waterborne-disease-detection/
├─ data/
│  ├─ raw/                 # original Kaggle CSV
│  └─ processed/           # cleaned & feature‑engineered CSV
├─ models/                 # saved models (.pkl)
├─ reports/
│  └─ figures/             # EDA plots, (optional) feature importance
├─ src/
│  ├─ __init__.py
│  ├─ config.py            # paths, feature lists, random seed
│  ├─ data_validation.py   # basic validation, ranges, missing values
│  ├─ data_preprocessing.py# cleaning + synthetic feature generation
│  ├─ eda.py               # simple EDA (stats + plots)
│  ├─ features.py          # train/val/test split helper
│  ├─ train.py             # model training & evaluation (LR, RF, XGB)
│  ├─ predict_pipeline.py  # WaterQualityPredictor class (inference)
│  └─ app_streamlit.py     # Streamlit web app
├─ requirements.txt
└─ README.md
This structure separates data, source code, models, and reports, similar to other professional water‑quality ML projects.

4. Setup and installation
Clone or copy the project folder.

Create and activate a virtual environment (Windows):

bash
python -m venv .venv
.\.venv\Scripts\activate
Install dependencies:

bash
pip install -r requirements.txt
Download the Kaggle water potability dataset and place water_potability.csv into data/raw/.​

5. Data processing and EDA
Clean and engineer features:

bash
python -m src.data_preprocessing
Handles missing numeric values with median imputation.

Adds synthetic columns (temperature, water_source_type, bacteria_ecoli, disease_risk).

Saves data/processed/water_quality_labeled.csv.

Exploratory Data Analysis:

bash
python -m src.eda
Logs basic statistics (mean, std, min, max).

Saves correlation heatmap and class distribution plots into reports/figures/.​

6. Model training
Train and evaluate models:

bash
python -m src.train
This script:

Creates stratified train/validation/test splits.

Builds a preprocessing pipeline:

Numeric: median imputation + standard scaling.

Categorical: most‑frequent imputation + one‑hot encoding.

Trains:

Logistic Regression (baseline).

Random Forest (with RandomizedSearchCV hyperparameter tuning).​

XGBoost classifier (tabular gradient boosting).

Evaluates with:

Accuracy, F1 score.

ROC‑AUC (binary Safe/Unsafe).

Classification report on validation set.

Best models are saved in models/ (e.g. safe_unsafe_rf.pkl).

7. Prediction pipeline
src/predict_pipeline.py defines WaterQualityPredictor:

Loads the trained Random Forest pipeline (safe_unsafe_rf.pkl).

Validates raw input from users:

Ensures required fields are present.

Checks ranges (e.g. pH 0–14, no negative values).

Constructs a one‑row DataFrame and runs predict_proba.

Returns:

safe_label: Safe or Unsafe.

prob_safe, prob_unsafe.

A configurable decision threshold (default 0.4) controls when prob_safe is considered Safe vs Unsafe, representing risk tolerance.​

8. Streamlit web app
Run the app:

bash
streamlit run src/app_streamlit.py
The app provides:

Input form for all water quality parameters: pH, hardness, solids (TDS), sulfate, turbidity, etc.

Dropdown for water_source_type (e.g. Municipal, Groundwater).

“Predict Safety” button that calls WaterQualityPredictor.

Output:

Final label: Safe or Unsafe.

Probability Safe / Unsafe displayed to three decimals.

Message indicating confidence (e.g. high risk, borderline, or confident safe) depending on probability bands.​

9. Notes and possible extensions
Add multiclass model for disease_risk (Typhoid, Cholera, Diarrhea, None) using the synthetic label.

Log to file instead of console (using logging handlers).

Containerize with Docker for deployment.

Add SHAP or more advanced feature importance for explainability.​

10. Disclaimer
This project is for educational and demonstration purposes only. It uses a public Kaggle dataset and synthetic labels and does not replace real laboratory water testing or official public‑health assessments.​



