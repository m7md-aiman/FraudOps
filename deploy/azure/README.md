# Azure deployment

## What's deployed

| Component | Resource | Notes |
|---|---|---|
| API serving `/predict` | Azure Container Instance (ACI) | `fraudops-m7md-2026.francecentral.azurecontainer.io:8000` |
| Image registry | Azure Container Registry (ACR) Basic | `acrfraudops2026.azurecr.io` |
| Future artifact store | Azure Blob (Storage Account `stfraudopsfr2026`, container `fraudops-artifacts`) | Provisioned, see "Blob status" below |
| Region | `francecentral` | Forced by the student-subscription region whitelist policy |
| Resource group | `rg-fraudops` | `az group delete -g rg-fraudops --yes` tears everything down |

Live verification on 2026-05-27:
```
GET  /health    -> {"status":"ok","model_loaded":true}
GET  /metadata  -> v2 @ Production, threshold=0.9999999996400997
POST /predict   -> known fraud p=1.000 FLAGGED; two legits p=0.000 / p=0.023 pass
```

## Why ACI, not a VM

The original Day 10 plan was a VM running MLflow tracking + FastAPI via
docker-compose. Azure for Students disallows it through two independent
constraints:

1. **VM cores quota = 0 in every region.** Standard B/D/etc. families all
   report `Current Limit: 0`. Quota increase requests take 24-72h and aren't
   guaranteed to be approved — too risky against a 4-day deadline.
2. **Region whitelist policy.** `westeurope`, `northeurope`, US regions etc.
   are all blocked. Only `francecentral`, `spaincentral`, `germanywestcentral`,
   `swedencentral`, `austriaeast` are permitted.

ACI uses a separate quota system that is open immediately and accepts the
allowed-region set. We deploy the FastAPI service as a single container; the
model + threshold are baked into the image via `scripts/11_export_production_model.py`.
This is the smallest credible production-shaped deployment that satisfies
the brief's "REST API for real-time predictions in cloud" requirement, and
it's defensible in viva — *"the registry/tracking story lives on the
engineering laptop (Days 1-9), and the production-snapshot export ships to
the cloud as an immutable container."*

## How the image gets built

`az acr build` (cloud-side build) is **also disallowed on student subs**
("ACR Tasks requests for the registry are not permitted"). So we build the
image locally with Docker Desktop and push:

```bash
# 1. Export current Production model + threshold into deploy/azure/model_artifacts/
.venv/Scripts/python.exe scripts/11_export_production_model.py

# 2. Get ACR creds and log Docker in
ACR_USER=$(az acr credential show --name acrfraudops2026 --query username -o tsv)
ACR_PASS=$(az acr credential show --name acrfraudops2026 --query "passwords[0].value" -o tsv)
echo "$ACR_PASS" | docker login acrfraudops2026.azurecr.io --username "$ACR_USER" --password-stdin

# 3. Build + push (5-10 min build, push depends on upload bandwidth)
docker build -t acrfraudops2026.azurecr.io/fraudops:v1 -f deploy/azure/Dockerfile .
docker push acrfraudops2026.azurecr.io/fraudops:v1

# 4. Deploy ACI from the pushed image
az container create --resource-group rg-fraudops --name aci-fraudops-api \
    --image acrfraudops2026.azurecr.io/fraudops:v1 \
    --os-type Linux --cpu 1 --memory 1.5 --ports 8000 \
    --ip-address Public --location francecentral \
    --registry-login-server acrfraudops2026.azurecr.io \
    --registry-username acrfraudops2026 --registry-password "$ACR_PASS" \
    --dns-name-label fraudops-m7md-2026
```

## Architecture

```
   laptop (engineer)                    Azure for Students (francecentral)
   ─────────────────                    ────────────────────────────────────
                                        ┌──────────────────────────┐
   scripts/11 ─────────►   model.pkl ──►│ ACR (acrfraudops2026)    │
                          metadata.json │   fraudops:v1             │
                                        └──────────┬───────────────┘
                                                   │ pull on container start
                                                   ▼
   curl /predict ───────────────────────►┌──────────────────────────┐
                                         │ ACI (aci-fraudops-api)   │
                                         │   uvicorn :8000          │
                                         │   ARTIFACT_SOURCE=local  │
                                         └──────────────────────────┘
```

The API reads model + threshold from the image (`ARTIFACT_SOURCE=local`,
`LOCAL_MODEL_DIR=/app/model_artifacts`) instead of an MLflow tracking server.
This trades the "always points at current Registry Production" property for
"works without exposing MLflow to the public internet" — defensible because
re-running scripts/11 + the build pipeline updates the image whenever the
registry promotes a new version.

## Blob status

The `fraudops-artifacts` container is provisioned but **currently unused**
by the live API (model artifacts are baked into the image, not loaded from
Blob). Wiring MLflow's artifact root to Blob is the documented next step:

```bash
# On any machine running training:
export MLFLOW_ARTIFACT_ROOT="wasbs://fraudops-artifacts@stfraudopsfr2026.blob.core.windows.net/mlruns"
export AZURE_STORAGE_CONNECTION_STRING="<from az storage account show-connection-string>"
```

Future training runs would land artifacts in Blob, and the next image
build would pick them up via the existing scripts/11 export.

## Costs (student credits)

| Item | Per-hour | Per-day |
|---|---|---|
| ACI (1 vCPU + 1.5 GB, running 24/7) | ~$0.05 | ~$1.20 |
| ACR Basic (10 GB included) | ~$0.007 | ~$0.17 |
| Storage account (730 MB used) | negligible | <$0.01 |
| Total | | ~$1.40 |

`az container stop -g rg-fraudops -n aci-fraudops-api` stops the API
billing between sessions; ACR + storage cost continues but is negligible.

`az group delete -g rg-fraudops --yes --no-wait` deletes everything in
one shot.

## Lessons learned (Azure for Students gotchas)

- VM core quota is 0 by default; quota request needed for any VM.
- Region whitelist policy blocks `westeurope`, US regions; allowed set is
  `francecentral / spaincentral / germanywestcentral / swedencentral / austriaeast`.
- ACR Tasks (`az acr build`) is disabled — local Docker required.
- ACI works out of the box once `Microsoft.ContainerInstance` and
  `Microsoft.ContainerRegistry` providers are registered.
