# FraudOps

End-to-end MLOps system for credit card fraud detection.
Capstone project for **AIN-3009 Artificial Intelligence Engineering**, Bahçeşehir University.

The deliverable is two things at once:

1. A binary classifier on the Kaggle [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) dataset (284,807 transactions, 0.172% positive).
2. The full MLOps lifecycle around that classifier, built on **MLflow**: experiment tracking, hyperparameter tuning, model registry, REST serving (FastAPI), and drift monitoring (Evidently). Cloud phase runs on a single Azure VM with Blob Storage for artifacts.

The MLOps lifecycle is the higher-weighted deliverable.

---

## Quickstart (local)

```bash
# 1. Create env (Python 3.11)
python -m venv .venv
source .venv/Scripts/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .

# 2. Drop the dataset (see data/README.md)
#    data/raw/creditcard.csv  (284,807 rows)

# 3. Copy env template
cp .env.example .env

# 4. Start MLflow tracking UI (separate terminal)
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000

# 5. Run the pipeline
python scripts/01_train_baselines.py
python scripts/02_tune_lgbm.py
python scripts/03_register_best.py

# 6. Serve the model
bash scripts/04_serve_local.sh
# curl -X POST localhost:8000/predict -H "content-type: application/json" -d @sample.json

# 7. Simulate streaming + drift
python scripts/05_simulate_stream.py
python scripts/06_drift_report.py
```

---

## Layout

```
src/fraudops/      package: data, features, training, registry, serving, monitoring
scripts/           thin CLI orchestrators
notebooks/         EDA + results
tests/             pytest
deploy/azure/      Dockerfiles + compose for the Phase 2 VM
reports/           report.md, figures/, demo_script.md
```

## Why these choices (defensible in viva)

- **PR-AUC over ROC-AUC** as the headline metric: 0.172% positives makes ROC-AUC misleadingly high (~0.97 by predicting mostly zeros). Average precision is the honest metric for severe imbalance.
- **Chronological split (not random)**: random splits leak future information into training and overstate generalization. The dataset has a `Time` column, so we sort by it.
- **`class_weight='balanced'` first, SMOTE as a comparison**: simpler, no synthetic data, easier to defend. SMOTE is run as a separate experiment so we can report the delta.
- **MLflow with SQLite backend + local artifact dir** for Phase 1, same code with `MLFLOW_TRACKING_URI` pointed at the Azure VM for Phase 2. Cloud-agnostic via env vars.
- **No DVC, Airflow, K8s, feature stores**. The brief asks for the MLflow lifecycle; extra tooling we can't defend in 5 minutes.

## Status

| Phase | Status |
|-------|--------|
| Day 1 — scaffold + EDA | in progress |
| Day 2 — split + LogReg baseline | pending |
| Day 3 — RF + LightGBM + XGBoost baselines | pending |
| Day 4 — Hyperopt tuning | pending |
| Day 5 — threshold tuning + winner | pending |
| Day 6 — Model Registry | pending |
| Day 7 — FastAPI service | pending |
| Day 8 — drift simulation | pending |
| Day 9 — v2 + version transitions | pending |
| Day 10 — Azure deployment | pending |
| Day 11 — report | pending |
| Day 12 — slides + zip | pending |
