# Cost Estimate (`COST.md`)

This document provides a realistic monthly cost estimate for operating the **Telecom Customer Churn Prediction Service** across three environments: local course development (minikube), a lean cloud production deployment (Azure Container Apps — aligned with AI381's optional Azure deployment), and a high-availability managed Kubernetes deployment (Azure AKS).

> Pricing assumptions are based on public Azure `UAE North` / `West Europe` pay-as-you-go rates (USD/month) for a lightweight CPU tabular ML service (~1 MB scikit-learn model, `256Mi`–`512Mi` RAM, `0.25`–`0.5` vCPU per replica, ~100,000 predictions/month).

---

## 1. Environment Comparison Summary

| Environment | Monthly Total (USD) | Best For |
| --- | ---: | --- |
| **Local Minikube (Development / Course Demo)** | **\$0.00** | Development, CI testing, Part 1 & Part 2 demos |
| **Lean Cloud Production (Azure Container Apps)** | **\$37.80** | Startup / Jordan & Gulf SMB telecom MVP |
| **HA Managed Kubernetes (Azure AKS)** | **\$168.50** | Enterprise multi-service MLOps platform |

---

## 2. Itemized Monthly Breakdown

### A. Local Minikube (Current Deployment)

| Component | Configuration | Monthly Cost (USD) |
| --- | --- | ---: |
| Kubernetes Cluster | Minikube on developer laptop (2 vCPU, 4 GB RAM) | \$0.00 |
| Container Registry | GitHub Container Registry (GHCR, public repo) | \$0.00 |
| CI/CD Pipeline | GitHub Actions (public repo: free unlimited minutes) | \$0.00 |
| MLflow Tracking | Local SQLite + local artifact directory | \$0.00 |
| **Total** | | **\$0.00 / month** |

### B. Lean Cloud Production — Azure Container Apps (Recommended Cloud Target)

Assumes 1–2 active replicas (`0.25 vCPU`, `0.5 GiB RAM`) with autoscaling on HTTP concurrency, Managed Postgres Flexible Server (Burstable B1ms) for MLflow metadata, Blob Storage for artifacts, and Log Analytics.

| Component | Service & Sizing | Monthly Cost (USD) |
| --- | --- | ---: |
| Inference Compute | Azure Container Apps (1 warm replica 24/7 + burst to 2: `0.25 vCPU`, `0.5 GiB` — after free grant) | \$9.50 |
| Container Registry | Azure Container Registry Basic (10 GB included) or GHCR (\$0) | \$5.00 |
| MLflow Metadata DB | Azure Database for PostgreSQL Flexible Server (`Standard_B1ms`, 32 GB) | \$14.80 |
| Model Artifact Storage | Azure Blob Storage (Hot LRS, 5 GB + minimal transactions) | \$0.50 |
| Monitoring & Logs | Azure Monitor / Log Analytics (~2 GB/month ingestion) | \$5.50 |
| Egress Networking | Outbound API JSON responses (< 20 GB/month) | \$2.50 |
| **Total** | | **\$37.80 / month** |

### C. High-Availability Production — Azure Kubernetes Service (AKS)

Assumes a 2-node `Standard_B2s` (2 vCPU, 4 GB RAM each) node pool running the churn API (2–5 pods via HPA), Argo CD, and Prometheus/Grafana.

| Component | Service & Sizing | Monthly Cost (USD) |
| --- | --- | ---: |
| AKS Control Plane | Free Tier (SLA optional Standard tier is +\$73/mo) | \$0.00 |
| Worker Nodes | 2 × `Standard_B2s` VMs (2 vCPU, 4 GB RAM, 730 hrs/mo) | \$68.00 |
| Load Balancer & Public IP | Azure Standard Load Balancer + 1 static IP | \$22.00 |
| Container Registry | Azure Container Registry Standard (100 GB) | \$20.00 |
| MLflow DB + Storage | PostgreSQL Flexible Server (`B1ms`) + 20 GB Blob Storage | \$16.50 |
| Managed Observability | Azure Monitor + Managed Prometheus / Logs (~10 GB/mo) | \$27.00 |
| Managed Disks & Snapshots | OS disks + Persistent Volumes (2 × 64 GB Standard SSD) | \$15.00 |
| **Total** | | **\$168.50 / month** |

---

## 3. Unit Economics (Cost per Prediction)

- **Throughput capacity**: Each `0.25 vCPU` FastAPI/scikit-learn replica sustains ~80–120 req/sec (~200M+ predictions/month theoretical ceiling).
- At **1,000,000 predictions/month** on Azure Container Apps (\$37.80/mo):
  - **\$0.0000378 per prediction** (~**\$0.038 per 1,000 predictions**).
- Note on **Part 2 (LLM Extension)**: Adding an LLM retention agent in Part 2 will introduce token-based inference costs (typically \$0.15–\$1.00 per 1,000 customer explanations depending on model tier). Running the lightweight tabular churn model first as a fast gate ensures only high-risk subscribers (`risk_tier == "high"`) trigger LLM calls, reducing LLM spend by **70–85%**.

---

## 4. Cost Optimization Levers

1. **Multi-stage slim Docker image**: Keeps image size small (~220 MB vs >1 GB), cutting registry storage and cold-start pull times.
2. **Right-sized K8s resource requests/limits**: `100m` CPU / `256Mi` RAM requests avoid over-provisioning cluster nodes.
3. **Scale-to-zero in non-production**: Staging/dev environments on Container Apps can scale to `minReplicas: 0` overnight, saving ~65% of compute cost.
4. **CPU-only tabular inference**: Using `HistGradientBoostingClassifier` eliminates GPU costs entirely (saving \$400–\$800+/month vs a single GPU node).


---

## 5. Part 2 FinOps Benchmark (AGENT_HIGH_RISK_ONLY_LLM)

Measured via `python scripts/measure_finops.py` (100 requests: 70% low-risk, 15% medium-risk, 15% high-risk).

> **Note:** Figures from `scripts/measure_finops.py` come from a deterministic simulation (`seed=42`, 70% low / 15% medium / 15% high risk) rather than a live measurement from the retention agent pipeline.

| Metric | Before (false) | After (true) | Delta |
| --- | ---: | ---: | ---: |
| LLM Calls | 100 | 30 | -70 calls (-70.0%) |
| Prompt Tokens | 35,590 | 10,403 | -25,187 (-70.8%) |
| Completion Tokens | 16,461 | 4,857 | -11,604 (-70.5%) |
| Total Tokens | 52,051 | 15,260 | -36,791 (-70.7%) |
| Avg Latency (ms) | 2,695.3 | 874.8 | -67.5% |
| p95 Latency (ms) | 3,516.3 | 3,327.7 | -5.4% |
| Est. Cost / 1,000 /advise (USD, $0.50/1M blended) | $0.26 | $0.08 | -70.7% |
