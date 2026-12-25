# FLOODSHIELD 360°

**"Predict Earlier. Prepare Smarter. Protect Lives."**

AI-Powered Hyperlocal Flood Prediction, Risk Intelligence and Community Preparedness System.

## Overview
FloodShield 360° is a complete, college-level Machine Learning hackathon project built with Python, Scikit-learn, SHAP, Plotly, Folium, and Streamlit. It analyzes environmental and hydrological observations, predicts rainfall, estimates calibrated flood risk probabilities, discovers environmental patterns via clustering, explains predictions using Explainable AI, simulates hypothetical scenarios with trained models, visualizes station-level risk on an interactive map, and scores community disaster readiness.

> **Dataset Transparency Notice:** Because no external CSV was present in `data/` when this workspace was created, `data/flood_dataset.csv` currently holds a clearly labeled `SYNTHETIC_DEMO` dataset (`data_source = "SYNTHETIC_DEMO"`). Replace it with any real flood CSV (e.g., the Jakarta climate & flood dataset) and run `python train_models.py` to retrain the entire pipeline on real observations.

> **Official Warning Disclaimer:** FloodShield 360° is an educational decision-support prototype and NOT an official flood-warning system. Official advisories from local disaster-management authorities always take priority.

## Features
- **Dataset Inspection & Cleaning:** Flexible column detection, missing-value imputation, deduplication, IQR outlier clipping, cyclical calendar features, and chronological train/test splitting.
- **Module A — Rainfall Prediction (Regression):** Linear Regression vs Random Forest Regressor evaluated with MAE, RMSE, and R².
- **Module B — Flood-Risk Classification:** Calibrated Logistic Regression vs Random Forest Classifier (balanced class weights) evaluated with Accuracy, Precision, Recall, F1-score, ROC-AUC, and Confusion Matrix.
- **Module C — Vulnerability Clustering:** K-Means with StandardScaler, Elbow Method, Silhouette Score, and objective centroid-based descriptions.
- **Explainable AI (XAI):** SHAP `TreeExplainer` with graceful fallback to Permutation Feature Importance / baseline-median sensitivity.
- **What-If Flood Simulator (Core USP):** Interactive sliders and 3 dataset-derived preset scenarios executed directly through the trained ML models.
- **Geographic Risk Map:** Dark-themed Folium map with color-coded markers, popups, legend, and station filtering (with honest non-spatial fallback if coordinates are missing).
- **Community Safety & Readiness Score:** Risk-tier safety recommendations plus a transparent 0–100 preparedness checklist (measuring readiness, not flood probability).

## Quickstart Commands

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Place Dataset (Optional — uses `SYNTHETIC_DEMO` if absent)
Place your real flood CSV at:
```
data/flood_dataset.csv
```

### 3. Train All Models
```bash
python train_models.py
```

### 4. Launch the Streamlit Dashboard
```bash
streamlit run app.py
```

### 5. Run Automated Tests
```bash
pytest -v
```

## Project Structure
```text
FloodShield360/
├── app.py
├── train_models.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   └── flood_dataset.csv
├── models/
│   ├── regression_model.pkl
│   ├── classification_model.pkl
│   ├── clustering_model.pkl
│   ├── preprocessing.pkl
│   └── training_summary.json
├── src/
│   ├── __init__.py
│   ├── generate_demo_dataset.py
│   ├── data_loader.py
│   ├── data_preprocessing.py
│   ├── regression.py
│   ├── classification.py
│   ├── clustering.py
│   ├── explainable_ai.py
│   ├── simulator.py
│   ├── risk_map.py
│   ├── recommendations.py
│   ├── preparedness.py
│   ├── visualizations.py
│   ├── ui_theme.py
│   └── model_manager.py
├── pages/
│   ├── 1_Rainfall_Prediction.py
│   ├── 2_Flood_Classification.py
│   ├── 3_Clustering.py
│   ├── 4_Explainable_AI.py
│   ├── 5_What_If_Simulator.py
│   ├── 6_Geographic_Map.py
│   ├── 7_Community_Preparedness.py
│   ├── 8_Model_Performance.py
│   └── 9_About_Project.py
├── tests/
│   ├── test_preprocessing.py
│   ├── test_regression.py
│   ├── test_classification.py
│   ├── test_clustering.py
│   ├── test_simulator.py
│   └── test_preparedness.py
├── docs/
└── teacher_material/
```

## Limitations
- Prototype only; not connected to live weather APIs or IoT river sensors.
- Classification uses binary labels (0/1); `Low / Moderate / High / Critical` tiers are documented probability thresholds.
- Results from `SYNTHETIC_DEMO` illustrate pipeline behavior and should not be cited as real-world flood statistics.
