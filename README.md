<p align="center">
  <img src="assets/readme/hero.svg" alt="Amazon Delivery Time Prediction — Regression &amp; Streamlit App" width="100%" />
</p>

<p align="center">
  <strong>End-to-end delivery time regression pipeline using scikit-learn, XGBoost, MLflow experiment tracking, and a Streamlit + Plotly app.</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT" /></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/XGBoost-MLflow-1890FF" alt="XGBoost & MLflow" />
  <img src="https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/github/last-commit/aswinkj2006/Amazon-Delivery-Time-Prediction" alt="Last Commit" />
</p>

---

## Overview

**Amazon Delivery Time Prediction** explores and models last-mile delivery durations from `amazon_delivery.csv` using geospatial distance (`distance_km`), agent age/rating, pickup delay, and order hour. The repository includes the full exploratory/modeling Jupyter notebook, an MLflow-tracked regression training script (`train.py`), pre-trained model artifacts (`models/best_model.pkl`, `models/scaler.pkl`), and a dark-themed Streamlit prediction dashboard (`app.py`).

## Features

- **Exploratory Analysis & Feature Engineering**: Documented in `Amazon_Delivery_Time_Prediction_Aswin_K_J (1).ipynb`.
- **MLflow Experiment Tracking (`train.py`)**: Compares Linear Regression, Random Forest, and XGBoost regressors on RMSE, MAE, and R².
- **Interactive Streamlit Predictor (`app.py`)**: Loads `models/best_model.pkl` and `models/scaler.pkl` to serve live delivery-time estimates with Plotly charts.

## Tech Stack

| Layer | Technology |
|---|---|
| Data & ML | `pandas`, `numpy`, `scikit-learn`, `xgboost`, `joblib` |
| Experiment Tracking | `mlflow` |
| Web UI & Charts | `streamlit`, `plotly`, `matplotlib`, `seaborn` |

## Getting Started

```bash
git clone https://github.com/aswinkj2006/Amazon-Delivery-Time-Prediction.git
cd Amazon-Delivery-Time-Prediction
pip install -r requirements.txt
streamlit run app.py
```

> **Note:** `train.py` expects a processed dataset at `data/processed/amazon_delivery_processed.csv`; pre-trained artifacts are already included in `models/` so `app.py` can run directly.

## Project Structure

```text
├── assets/readme/                                      # README hero SVG
├── models/                                             # Saved best_model.pkl & scaler.pkl
├── amazon_delivery.csv                                 # Source delivery dataset
├── Amazon_Delivery_Time_Prediction_Aswin_K_J (1).ipynb # EDA & modeling notebook
├── app.py                                              # Streamlit + Plotly prediction app
├── train.py                                            # MLflow regression training script
└── requirements.txt                                    # Python dependencies
```

## License

This project is licensed under the [MIT License](LICENSE).

## Author

**Aswin K J** — [@aswinkj2006](https://github.com/aswinkj2006)
