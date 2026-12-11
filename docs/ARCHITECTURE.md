# System Architecture

This document describes the architecture, component responsibilities, request/change flows, and engineering trade-offs of the **Telecom Customer Churn Prediction Service** (AI381 Project Part 1 · Group 27).

---

## High-Level Architecture Diagram

```mermaid
flowchart TB
    subgraph Dev["1. Development & Experimentation"]
        Code[Source Code & Tests<br/>src/app, src/ml, tests/]
        Train[MLflow Training<br/>src/ml/train.py]
        MLflow[(MLflow Tracking &<br/>Model Registry)]
        Gate{MLflow Promotion Gate<br/>src/ml/promote.py}
        ProdBundle[models/production/<br/>model.joblib + metadata.json]
        Train --> MLflow --> Gate
        Gate -- "Pass: ROC-AUC >= 0.78, F1 >= 0.55<br/>& beats @production + 0.005" --> ProdBundle
        Gate -- "Fail: Block" --> MLflow
    end

    subgraph CI["2. Continuous Integration (GitHub Actions)"]
        Repo[(GitHub Repo: main)]
        LintTest[Ruff Lint + Bandit SAST<br/>+ Pytest 19 Tests + Kustomize Check]
        BuildScan[Docker Multi-Stage Build<br/>+ Trivy Image Vulnerability Scan]
        GHCR[(GitHub Container Registry<br/>ghcr.io)]
        Repo --> LintTest --> BuildScan --> GHCR
    end

    subgraph Runtime["3. GitOps & Minikube Kubernetes Cluster"]
        Argo[GitOps Controller / Kustomize<br/>gitops/argocd-application.yaml -> k8s/]
        Svc[Kubernetes Service<br/>NodePort :30080 -> :8000]
        subgraph Deploy["Deployment: churn-api (replicas: 2, RollingUpdate)"]
            Pod1[Pod 1: FastAPI + Uvicorn<br/>Non-root UID 10001<br/>/health, /ready, /predict, /metrics]
            Pod2[Pod 2: FastAPI + Uvicorn<br/>Non-root UID 10001<br/>/health, /ready, /predict, /metrics]
        end
        HPA[HorizontalPodAutoscaler<br/>2-5 replicas @ 70% CPU]
        PDB[PodDisruptionBudget<br/>minAvailable: 1]
        CM[ConfigMap<br/>CHURN_* env vars]
        Argo --> Deploy
        Svc --> Pod1
        Svc --> Pod2
        HPA -. scales .-> Deploy
        PDB -. protects .-> Deploy
        CM -. injects env .-> Deploy
    end

    Code --> Repo
    ProdBundle --> Repo
    Repo --> Argo
    GHCR -. pulls image .-> Deploy

    Client[Web / Mobile / Part 2 LLM Agent] -->|HTTP POST /predict| Svc
```

---

## Component Responsibilities

| Component | Location | Responsibility |
| --- | --- | --- |
| **FastAPI Inference Service** | `src/app/` | Validates subscriber features with Pydantic v2, serves `/predict`, `/predict/batch`, `/health`, `/ready`, `/model/info`, and exports Prometheus `/metrics`. |
| **ML Training & Pipeline** | `src/ml/data.py`, `pipeline.py`, `train.py` | Generates deterministic telecom churn data, builds `ColumnTransformer` + classifier pipelines, and logs parameters, metrics, and models to MLflow. |
| **MLflow Promotion Gate** | `src/ml/promote.py` | Enforces quality floors (`roc_auc >= 0.78`, `f1 >= 0.55`) and requires a `+0.005` ROC-AUC gain over `@production` before updating the alias and exporting `models/production/`. |
| **Multi-Stage Dockerfile** | `Dockerfile` | Builds a minimal, non-root (`UID 10001`) Python 3.11 slim image with pinned dependencies, layer caching, and an HTTP `HEALTHCHECK`. |
| **CI Pipeline** | `.github/workflows/ci.yml` | Runs Ruff, Bandit SAST, 19 Pytest tests, MLflow gate verification, Kustomize validation, Trivy container scanning, and pushes tagged images to GHCR on `main`. |
| **Kubernetes & GitOps** | `k8s/`, `gitops/` | Declares Namespace, ConfigMap, 2-replica Deployment (with probes, resource limits, and read-only root filesystem), Service, HPA, PDB, and an Argo CD `Application` for automated self-healing GitOps sync. |

---

## Request Flow (`POST /predict`)

1. A client (or the Part 2 LLM retention agent) sends `POST /predict` with subscriber attributes to the Kubernetes `NodePort` Service (`churn-api-svc`).
2. The Service load-balances the request to a healthy Pod whose `readinessProbe` (`GET /ready`) is passing.
3. FastAPI validates the JSON payload against `CustomerFeatures` (returning `422 Unprocessable Entity` on invalid ranges or categories).
4. `ModelService` converts the payload into a feature DataFrame matching the training schema and runs `pipeline.predict_proba()`.
5. The service computes the risk tier (`low`, `medium`, `high`), extracts human-readable `risk_factors`, increments Prometheus counters (`churn_predictions_total`) and latency histograms, and returns `PredictionResponse` with `model_version` and `latency_ms`.

## Change Flow (Code or Model Update)

1. A developer trains a challenger model (`make train`) and runs `make promote`.
2. If the promotion gate approves the model, it updates MLflow's `@production` alias and exports `models/production/model.joblib` + `metadata.json`.
3. The change is committed and opened as a Pull Request to `main`.
4. GitHub Actions runs linting, Bandit SAST, all 19 tests, MLflow gate check, Kustomize validation, Docker build, and Trivy scan.
5. Upon merge to `main`, CI pushes the immutable image tagged with the Git SHA and `latest` to GHCR.
6. GitOps (Argo CD or `kubectl apply -k k8s/`) reconciles the cluster state using a zero-downtime `RollingUpdate` (`maxUnavailable: 0`, `maxSurge: 1`).

---

## Key Design Decisions & Trade-Offs

1. **Baking the promoted model artifact into the container image** (`models/production/`):
   - *Why*: Guarantees immutable, reproducible deployments—every container image SHA is cryptographically tied to one exact model version, and pods start in < 2 seconds without external object-store latency.
   - *Trade-off*: Deploying a new model requires rebuilding and rolling out the container image rather than hot-reloading from S3/MLflow at runtime. For a ~1 MB tabular model, this trade-off strongly favors reliability and rollback simplicity.
2. **Separating `/health` (liveness) and `/ready` (readiness)**:
   - *Why*: If the model fails to load, `/ready` returns `503` so Kubernetes stops routing traffic to the pod while `/health` stays `200` (`degraded`) so operators can inspect logs instead of triggering an endless CrashLoopBackOff.
3. **Read-only root filesystem + non-root user (`UID 10001`)**:
   - *Why*: Follows defense-in-depth container security (Lab 2 + K8s best practices) and prevents runtime tampering; `/tmp` is mounted as an `emptyDir` for any ephemeral scratch space.

