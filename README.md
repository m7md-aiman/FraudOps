<div align="center">

# 💳 FraudOps

### An End-to-End MLOps System for Credit-Card Fraud Detection

**A production-shaped MLOps lifecycle — experiment tracking, tuning, a model registry, REST serving, drift monitoring, and a live cloud deployment — built around a fraud classifier on a severely imbalanced dataset (0.172 % positives).**

[![Live API](https://img.shields.io/badge/🌐_Live_API-Azure_Container_Instance-0F1E3D?style=for-the-badge)](http://fraudops-m7md-2026.francecentral.azurecontainer.io:8000)
&nbsp;
[![Swagger Docs](https://img.shields.io/badge/⚡_Interactive_Docs-Swagger_UI-009688?style=for-the-badge)](http://fraudops-m7md-2026.francecentral.azurecontainer.io:8000/docs)

<br/>

![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-2.13-0194E2?logo=mlflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4-F7931E?logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-serving-009688?logo=fastapi&logoColor=white)
![Evidently](https://img.shields.io/badge/Evidently-drift_monitoring-ED0400)
![Azure](https://img.shields.io/badge/Azure-ACI_%2B_ACR-0078D4?logo=microsoftazure&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-containerized-2496ED?logo=docker&logoColor=white)
![Tests](https://img.shields.io/badge/tests-31_passing-brightgreen)

*Capstone · **AIN-3009 Artificial Intelligence Engineering** · Bahçeşehir University*

</div>

---

## 🎯 What this is

FraudOps is **two deliverables at once**, with the MLOps lifecycle weighted higher:

1. **A fraud classifier** trained on Kaggle's [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) dataset — 284,807 transactions, only **492 fraudulent (0.172 %)**.
2. **The full MLOps lifecycle** around it, built on **MLflow**: experiment tracking → hyperparameter tuning → model registry → REST serving (FastAPI) → drift monitoring (Evidently) → drift-response retrain → **live Azure deployment**.

> [!NOTE]
> **The champion is a Logistic Regression with `class_weight='balanced'`** — **PR-AUC 0.873**, **recall 0.794 at precision ≥ 0.9** on the held-out time slice. It's registered as `fraudops-classifier v2 @ Production` in MLflow and served from Azure Container Instances behind a public IP.

---

## 📑 Table of contents

- [Live demo](#-live-demo)
- [The pipeline](#-the-pipeline)
- [Modelling results](#-modelling-results)
- [The MLOps lifecycle](#-the-mlops-lifecycle-the-graded-deliverable)
- [Cloud deployment](#-cloud-deployment)
- [Key engineering decisions](#-key-engineering-decisions-defensible-in-viva)
- [Tech stack](#-tech-stack)
- [Quick start](#-quick-start)
- [Project layout](#-project-layout)
- [Limitations & honest tradeoffs](#-limitations--honest-tradeoffs)
- [Author](#-author)

---

## 🌐 Live demo

The API is deployed as a public-IP container on **Azure Container Instances**:

🔗 **http://fraudops-m7md-2026.francecentral.azurecontainer.io:8000**

| Endpoint | What it does |
|---|---|
| [`GET /`](http://fraudops-m7md-2026.francecentral.azurecontainer.io:8000) | Landing page with live model status |
| [`GET /docs`](http://fraudops-m7md-2026.francecentral.azurecontainer.io:8000/docs) | Interactive Swagger UI — try `/predict` in the browser |
| [`GET /health`](http://fraudops-m7md-2026.francecentral.azurecontainer.io:8000/health) | Liveness + whether the model loaded |
| [`GET /metadata`](http://fraudops-m7md-2026.francecentral.azurecontainer.io:8000/metadata) | Model name, version, stage, threshold, feature list |
| `POST /predict` | Score one transaction or a batch → probability + fraud decision |

```jsonc
// GET /health
{ "status": "ok", "model_loaded": true }

// GET /metadata
{ "model_name": "fraudops-classifier", "model_version": "2",
  "model_stage": "Production", "threshold": 0.9999999996400997, ... }

// POST /predict  →  known fraud p=1.000 FLAGGED · two legits p=0.000 / p=0.023 pass
```

> [!TIP]
> The container may be **stopped between sessions to save student credits** (`az container stop`). If an endpoint doesn't respond, that's why — everything reproduces locally in minutes (see [Quick start](#-quick-start)).

---

## 🔧 The pipeline

A single `fraudops` package under `src/`, driven by thin numbered orchestrator scripts (one per workflow stage). Every training run, metric, and artifact is logged to MLflow.

```mermaid
flowchart LR
    A["Kaggle CSV<br/>284,807 tx · 0.172% fraud"] --> B["Chronological split<br/>60% train · 40% stream"]
    B --> C["Baselines<br/>LR · RF · LightGBM · XGB"]
    C --> D["Hyperopt TPE<br/>60 trials"]
    D --> E["Threshold tuning<br/>recall @ precision ≥ 0.9"]
    E --> F[("MLflow<br/>128 runs tracked")]
    F --> G["Model Registry<br/>v1 → Archived · v2 → Production"]
    G --> H["FastAPI serving<br/>/health · /metadata · /predict"]
    B --> I["Stream replay<br/>4 time windows"]
    I --> J["Evidently drift<br/>8 HTML reports"]
    J --> K["Drift-response retrain → v2"]
    K --> G
```

---

## 📊 Modelling results

All four models share the same time-based 80/20 holdout from the training half.

| Model | PR-AUC | ROC-AUC | recall @ P≥0.9 | F1 @ 0.5 |
|---|:--:|:--:|:--:|:--:|
| **Logistic Regression (balanced)** 🏆 | **0.873** | 0.978 | **0.794** | 0.130 † |
| Random Forest | 0.831 | 0.980 | 0.825 | 0.851 |
| XGBoost (tuned) | 0.876 | 0.989 | 0.784 | 0.804 |
| LightGBM (tuned) | 0.861 | 0.958 | 0.763 | 0.747 |
| SMOTE + XGBoost | 0.838 | — | 0.753 | — |

<sub>† LogReg's F1@0.5 is intentionally low — `class_weight='balanced'` shifts the boundary so 0.5 is no longer optimal; threshold tuning recovers it.</sub>

> [!IMPORTANT]
> **The genuine finding:** a regularized **linear baseline beat a heavily-tuned gradient booster** on the operational metric. In this PCA-projected feature space the class boundary is largely linear, so the extra capacity of tree ensembles buys no meaningful generalization. Same data, same holdout, same threshold procedure — a real result, not a setup artifact. *"Simpler model wins ties"* broke the tie.

<details>
<summary><b>🐛 The LightGBM debugging story — a 10× PR-AUC swing from one config flag</b></summary>

<br/>

The initial LightGBM baseline scored **PR-AUC 0.07** while ROC-AUC was 0.87 — it ranked positives moderately but was dominated by false positives at the top.

| Attempt | Configuration | PR-AUC |
|:--:|---|:--:|
| 1 | `is_unbalance=True`, default `min_child_samples=20` | 0.07 |
| 2 | `scale_pos_weight=519`, default `boost_from_average=True` | 0.03 |
| **3 (fix)** | `scale_pos_weight=519`, `boost_from_average=False`, `min_child_samples=1` | **0.76** |

**Root cause:** with 0.18 % positives, `boost_from_average=True` initializes log-odds at ≈ −6; a 519× positive reweighting then blows up gradient updates beyond recovery. Disabling it and allowing 1-sample leaves restores normal learning. *This single non-obvious flag illustrates why honest MLOps discipline — consistent metrics, run tracking, defensible configs — matters more than algorithm choice on imbalanced problems.*

</details>

---

## 🔁 The MLOps lifecycle (the graded deliverable)

| Stage | What was built | Numbers |
|---|---|---|
| **📈 Experiment tracking** | Params, metrics, tags, fitted pipeline, PR-curve + confusion-matrix figures → MLflow (SQLite backend, local artifact store) | **128 runs** logged |
| **🎛️ Hyperparameter tuning** | Nested TPE (Bayesian) search over LightGBM + XGBoost, optimizing PR-AUC | **60 trials** |
| **🗃️ Model registry** | `v1: None → Staging → Production`, then `v2` retrained & promoted with `v1 → Archived`. **Threshold ships as a model-version tag** so the operating point travels with the artifact | v1 Archived · **v2 Production** |
| **🚀 REST serving** | FastAPI, 3 endpoints, two loader factories (`registry` for laptop, `local` for cloud), model loaded once at startup via lifespan | **31 pytest cases** |
| **📉 Drift monitoring** | Stream replayed through Production model in 4 time windows; per-window PR-AUC / recall / positive-rate logged as MLflow time-series; Evidently KS-test data-drift + quality reports | **8 drift reports** |
| **🔄 Drift-response retrain** | v2 trained on train + recent stream data, evaluated on the newest slice; **+9.6 % relative PR-AUC** over v1; live registry handover verified | v2 wins |

<details>
<summary><b>📉 Drift results across the 4 stream windows</b></summary>

<br/>

| Window | Rows | Positives | Pos. rate | PR-AUC | recall @ P≥0.9 |
|:--:|:--:|:--:|:--:|:--:|:--:|
| 0 | 29,709 | 25 | 0.084 % | 0.60 | 0.36 |
| 1 | 30,459 | 36 | 0.118 % | 0.82 | 0.78 |
| 2 | 29,669 | 50 | 0.169 % | 0.83 | 0.72 |
| 3 | 24,086 | 21 | 0.087 % | 0.60 | 0.57 |

Performance drops materially in windows 0 and 3 — a **real** (not synthetic) trigger for the Day-9 retrain. A sanity check in `notebooks/03_drift_sanity` shifts the `Amount` column by +€500 and confirms the detector responds *specifically* to columns that actually drift (drift_score 0.044 → 1.966, other 28 features unchanged) — so production gating should use effect-size thresholds (PSI), not raw statistical significance.

</details>

---

## ☁️ Cloud deployment

The original single-VM plan was blocked by three independent **Azure-for-Students** constraints (VM core quota = 0, a region whitelist, and disabled `az acr build`). The adaptation — build the image locally, push to ACR, run on ACI — is the smallest credible production-shaped deployment that satisfies the "REST API in the cloud" requirement.

```mermaid
flowchart LR
    subgraph laptop["🖥️ Engineer laptop"]
      exp["scripts/11 export<br/>model.pkl + metadata.json"]
    end
    subgraph azure["☁️ Azure for Students · francecentral"]
      acr["ACR<br/>acrfraudops2026<br/>fraudops:v1"]
      aci["ACI · aci-fraudops-api<br/>uvicorn :8000<br/>ARTIFACT_SOURCE=local"]
    end
    exp -->|"docker push"| acr
    acr -->|"pull on container start"| aci
    client["curl /predict"] --> aci
```

The container reads the model + threshold **baked into the image** (`ARTIFACT_SOURCE=local`) rather than exposing an MLflow server to the internet — re-running `scripts/11` + the build pipeline refreshes the image whenever the registry promotes a new version. Running cost ≈ **$1.40/day** (ACI + ACR Basic + storage). Full details in [`deploy/azure/README.md`](deploy/azure/README.md).

---

## 🧭 Key engineering decisions (defensible in viva)

- **PR-AUC over ROC-AUC** — with 0.172 % positives, always predicting "legit" scores 99.83 % accuracy and ROC-AUC ≈ 0.97 while catching **zero** criminals. Average precision stays honest under severe imbalance.
- **Recall at precision ≥ 0.9** as the operational metric — *"how many frauds can we catch while keeping false alarms below the investigator's pain threshold?"* — is what a fraud team actually optimizes.
- **Chronological split, not random** — the dataset has a `Time` column; random splits leak future transactions into training and overstate generalization. (The fraud rate naturally halving between the two halves is itself a real label-drift signal the monitoring story exploits.)
- **`class_weight` / `scale_pos_weight` first, SMOTE only as a comparison** — SMOTE lost by 0.037 PR-AUC and was rejected; simpler is easier to defend.
- **Threshold as a registry tag** — the operating point travels with the artifact; no out-of-band config to drift out of sync.
- **No DVC / Airflow / K8s / feature stores** — the brief asks for the MLflow lifecycle; extra tooling that can't be justified in a 5-minute defense was deliberately left out.

---

## 🧰 Tech stack

| Area | Tools |
|---|---|
| **Language** | Python 3.11 (pinned deps, `ruff` + `black`, type hints throughout) |
| **Modelling** | scikit-learn · LightGBM · XGBoost · imbalanced-learn (SMOTE) |
| **Tuning** | Hyperopt (TPE / Bayesian optimization) |
| **MLOps** | MLflow 2.13 (tracking · registry · SQLite backend) |
| **Serving** | FastAPI · Uvicorn · Pydantic v2 |
| **Monitoring** | Evidently (KS-test data drift + classification quality) |
| **Cloud** | Azure Container Registry + Container Instances + Blob Storage · Docker |
| **Testing** | pytest · httpx (FastAPI TestClient) — 31 cases |

---

## 🚀 Quick start

> Python **3.11** (the project pins `>=3.11,<3.12`).

```bash
# 1. Clone + environment
git clone https://github.com/m7md-aiman/FraudOps.git
cd FraudOps
python -m venv .venv
source .venv/Scripts/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .

# 2. Drop the dataset at data/raw/creditcard.csv  (see data/README.md)
python scripts/00_check_dataset.py

# 3. Copy the env template
cp .env.example .env

# 4. Start the MLflow tracking UI (separate terminal)
mlflow ui --backend-store-uri sqlite:///mlflow.db

# 5. Run the pipeline
python scripts/01a_make_split.py            # chronological split
python scripts/01_train_baselines.py        # LogReg baseline
python scripts/02_train_tree_baselines.py   # RF · LightGBM · XGBoost
python scripts/03_tune_trees.py             # Hyperopt (TPE) tuning
python scripts/04_tune_thresholds.py        # recall @ precision ≥ 0.9
python scripts/05_smote_comparison.py       # SMOTE comparison
python scripts/06_register_champion.py      # register v1 → Production
python scripts/08_simulate_stream.py        # replay stream in windows
python scripts/09_drift_report.py           # Evidently drift reports
python scripts/10_train_and_promote_v2.py   # drift-response retrain → v2

# 6. Serve the model (registry loader for local dev)
uvicorn fraudops.serving.api:app --host 0.0.0.0 --port 8000
# open http://localhost:8000/docs

# 7. Run the tests
pytest
```

---

## 🗂️ Project layout

```
src/fraudops/
  config.py            env-driven config (same code local ↔ cloud)
  data/                load.py (+ integrity checks) · split.py (chronological)
  features/            transform.py (feature columns / preprocessing)
  training/            baseline.py · metrics.py (PR-AUC, recall@P) · threshold.py · tune.py
  registry/            promote.py (stage transitions + threshold tag)
  serving/             api.py (FastAPI, 2 loaders) · schema.py (Pydantic contracts)
  monitoring/          drift.py (Evidently) · retrain_v2.py
scripts/               00..13 — numbered orchestrators (split → train → tune → register → serve → monitor → deploy → report)
notebooks/             01_eda · 03_drift_sanity
tests/                 test_data_split · test_threshold · test_promote · test_api  (31 cases)
deploy/azure/          Dockerfile + deployment guide (ACR/ACI)
Documentation/         FraudOps_Report.pdf · FraudOps_Slides.pptx
data/                  README (how to fetch the dataset) — CSV not committed
```

---

## ⚠️ Limitations & honest tradeoffs

- **Threshold sits at saturation** (≈ 0.99999999, the highest unique probability LogReg+balanced emits). Functionally correct (the API uses `>=`), but a calibrated classifier or a periodic fresh-holdout threshold would be more robust.
- **PCA-anonymized features (V1–V28)** prevent per-prediction explanations — SHAP on the components isn't meaningful. A real system would use un-anonymized features behind privacy controls or a separate rules engine for reason codes.
- **Dataset spans only 2 days** — the drift story is real but modest; production would want a longer window and continuous incremental retraining.
- **ACI is not auto-scaling** and there was **no v1-vs-v2 canary** — the promotion was an immediate swap. App Service / Container Apps / AKS would need quota requests on this subscription.

Full treatment in [`Documentation/FraudOps_Report.pdf`](Documentation/FraudOps_Report.pdf).

---

## 👤 Author

**Mohamed Alkhozendar**
*AIN-3009 — Artificial Intelligence Engineering · Bahçeşehir University · June 2026*

<div align="center">
<br/>

**[🌐 Live API](http://fraudops-m7md-2026.francecentral.azurecontainer.io:8000)** · **[⚡ Swagger Docs](http://fraudops-m7md-2026.francecentral.azurecontainer.io:8000/docs)** · **[📄 Full Report](Documentation/FraudOps_Report.pdf)**

</div>
