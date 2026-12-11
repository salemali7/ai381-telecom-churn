# Telecom Customer Churn Prediction Service

**AI381 · Machine Learning Operations · Project Part 1 (Group 27)**

A production-grade Machine Learning inference service that predicts telecom subscriber churn probability, risk tier, and transparent risk factors—built with FastAPI, scikit-learn, MLflow (with an automated promotion gate), Docker (multi-stage, non-root), GitHub Actions CI (tests, Bandit SAST, Trivy image scan, GHCR push), and Kubernetes/GitOps manifests for minikube.

---

## One-Command Start

Start the containerized FastAPI service with the promoted production model in one command:

```bash
make up
```
*(or directly: `docker compose up --build -d`)*

Verify it is live:

```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "tenure_months": 4,
    "monthly_charges": 98.5,
    "total_charges": 394.0,
    "support_calls": 5,
    "monthly_data_gb": 185.0,
    "has_tech_support": false,
    "has_roaming_bundle": false,
    "contract_type": "month-to-month",
    "internet_service": "fiber",
    "payment_method": "electronic_check"
  }'
```

Interactive OpenAPI docs are available at `http://localhost:8000/docs`.

---

## Architecture

See the full architecture document and data/change flows in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

```mermaid
flowchart LR
    Dev[Developer / Git Push] --> GH[GitHub Repository main]
    GH --> CI[GitHub Actions CI<br/>Ruff + Bandit + Pytest + Trivy]
    CI --> GHCR[(GHCR Image Registry)]
    ML[MLflow Training<br/>src/ml/train.py] --> Gate{Promotion Gate<br/>ROC-AUC >= floor &<br/>beats @production}
    Gate -- Approved --> Bundle[models/production/<br/>model.joblib + metadata.json]
    Gate -- Rejected --> Reject[Block Promotion]
    Bundle --> CI
    GH --> GitOps[GitOps Manifests<br/>k8s/ + Argo CD App]
    GitOps --> K8s[Minikube Cluster<br/>Deployment x2 + Probes + HPA + PDB]
    GHCR --> K8s
    Client[API Client / Part 2 LLM Agent] --> K8s
```

---

## Project Structure

```text
.
├── .github/workflows/ci.yml      # CI: lint, SAST, pytest, MLflow gate check, Trivy scan, GHCR push
├── Dockerfile                    # Multi-stage, pinned slim Python, non-root user, HEALTHCHECK
├── docker-compose.yml            # One-command local container run
├── Makefile                      # Developer & operator shortcuts
├── COST.md                       # Realistic monthly cloud vs local cost estimate
├── docs/
│   ├── ARCHITECTURE.md           # System diagram, component roles, request & change flows
│   └── RUNBOOK.md                # Deploy, verify, pod recovery, rollback & troubleshooting
├── gitops/
│   └── argocd-application.yaml   # Argo CD GitOps Application pointing to k8s/ on main
├── k8s/
│   ├── namespace.yaml            # Dedicated telecom-churn namespace
│   ├── configmap.yaml            # Runtime configuration
│   ├── deployment.yaml           # 2 replicas, RollingUpdate, probes, resource limits, securityContext
│   ├── service.yaml              # NodePort service (port 80 -> 8000, nodePort 30080)
│   ├── hpa.yaml                  # HorizontalPodAutoscaler (2..5 replicas @ 70% CPU)
│   ├── pdb.yaml                  # PodDisruptionBudget (minAvailable: 1)
│   └── kustomization.yaml        # Kustomize entrypoint
├── models/production/            # Promoted model artifact & metadata exported by MLflow gate
├── src/
│   ├── app/
│   │   ├── config.py             # Pydantic BaseSettings
│   │   ├── main.py               # FastAPI app, endpoints, Prometheus metrics
│   │   ├── model_loader.py       # Artifact loader & risk factor explainer
│   │   └── schemas.py            # Strict Pydantic v2 request/response contracts
│   └── ml/
│       ├── data.py               # Deterministic telecom churn dataset generator
│       ├── pipeline.py           # scikit-learn ColumnTransformer + classifier pipelines
│       ├── train.py              # MLflow training & model registry logging
│       └── promote.py            # Automated MLflow promotion gate & bundle exporter
└── tests/
    ├── conftest.py               # Shared pytest fixtures
    ├── test_api.py               # 13 API, schema, readiness & metrics tests
    └── test_ml_pipeline.py       # 6 ML pipeline & MLflow promotion gate tests
```

---

## API Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/` | Service metadata and endpoint discovery |
| `GET` | `/health` | Liveness probe (process health, uptime, loaded model status) |
| `GET` | `/ready` | Readiness probe (`200` when model is loaded, `503` otherwise) |
| `GET` | `/model/info` | Promoted model version, algorithm, metrics, and threshold |
| `POST` | `/predict` | Single customer churn probability, risk tier, and risk factors |
| `POST` | `/predict/batch` | Batch churn prediction (1–100 subscribers) |
| `GET` | `/metrics` | Prometheus metrics (`churn_api_requests_total`, `churn_predictions_total`, latency histogram) |

---

## Local Development, MLflow & Tests

```bash
# 1. Create virtualenv and install dependencies
make setup

# 2. Train baseline and challenger models tracked in MLflow
make train

# 3. Run the MLflow promotion gate (promotes only if better than @production)
make promote

# 4. Run linter, security scan, and all 19 automated tests
make lint
make security
make test

# 5. Run FastAPI locally without Docker
make run
```

---

## Minikube Deployment (GitOps)

```bash
minikube start --cpus=2 --memory=4096
make k8s-deploy
make k8s-status
make k8s-test-recovery
```

Full deployment, verification, and rollback procedures are documented in [docs/RUNBOOK.md](docs/RUNBOOK.md).

---

## Documentation Index

- **Architecture & Flows**: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- **Operations Runbook**: [docs/RUNBOOK.md](docs/RUNBOOK.md)
- **Cost Estimate**: [COST.md](COST.md)

