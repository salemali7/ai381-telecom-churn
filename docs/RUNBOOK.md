# Operations Runbook

This runbook covers deployment, verification, self-healing tests, rollback procedures, and incident response for the **Telecom Customer Churn Prediction Service**.

---

## Service Level Objectives (SLOs)

| Indicator (SLI) | Target (SLO) | Measurement |
| --- | --- | --- |
| Availability | >= 99.5% | `GET /ready` returning HTTP `200` |
| Inference Latency (p95) | < 100 ms | `churn_prediction_latency_seconds` histogram on `/metrics` |
| Model Quality | ROC-AUC >= 0.78, F1 >= 0.55 | Enforced automatically by `src/ml/promote.py` |
| Pod Recovery Time | < 30 seconds | Kubernetes ReplicaSet recreation after pod deletion |

---

## 1. Deployment Procedures

### Option A: One-Command Local Docker Start

```bash
make up
curl -s http://localhost:8000/health | python3 -m json.tool
```

### Option B: Minikube Deployment (Kustomize / GitOps Manifests)

1. Start minikube (if not already running):
   ```bash
   minikube start --cpus=2 --memory=4096
   minikube addons enable metrics-server
   ```
2. Build the container image inside minikube's Docker daemon and apply the Git manifests:
   ```bash
   eval $(minikube docker-env)
   docker build -t telecom-churn-service:local .
   kubectl apply -k k8s/
   kubectl -n telecom-churn rollout status deployment/churn-api --timeout=120s
   ```
3. Access the service:
   ```bash
   minikube service churn-api-svc -n telecom-churn --url
   # Or port-forward directly:
   kubectl -n telecom-churn port-forward svc/churn-api-svc 8080:80
   ```

### Option C: Continuous GitOps with Argo CD (Optional on Minikube)

```bash
kubectl create namespace argocd
kubectl apply -n argocd -f https://raw.githubusercontent.com/argoproj/argo-cd/stable/manifests/install.yaml
kubectl apply -f gitops/argocd-application.yaml
```

Argo CD will continuously reconcile `k8s/` from `main` with `prune: true` and `selfHeal: true`.

---

## 2. Post-Deployment Verification (Smoke Tests)

Assume `BASE_URL=http://localhost:8080` (via `port-forward` or `minikube service --url`):

```bash
# 1. Health & Readiness
curl -fsS "$BASE_URL/health"
curl -fsS "$BASE_URL/ready"

# 2. Model metadata
curl -fsS "$BASE_URL/model/info"

# 3. Prediction smoke test (high-risk subscriber)
curl -fsS -X POST "$BASE_URL/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "tenure_months": 3,
    "monthly_charges": 110.0,
    "total_charges": 330.0,
    "support_calls": 5,
    "monthly_data_gb": 190.0,
    "has_tech_support": false,
    "has_roaming_bundle": false,
    "contract_type": "month-to-month",
    "internet_service": "fiber",
    "payment_method": "electronic_check"
  }'

# 4. Prometheus metrics
curl -fsS "$BASE_URL/metrics" | grep churn_
```

---

## 3. Pod Failure & Self-Healing Verification

Confirm Kubernetes automatically replaces a failed pod while the remaining replica serves traffic without downtime:

```bash
# Inspect current pods (expect 2/2 Running)
kubectl -n telecom-churn get pods -l app=churn-api

# Delete one pod to simulate a crash
POD=$(kubectl -n telecom-churn get pods -l app=churn-api -o jsonpath='{.items[0].metadata.name}')
kubectl -n telecom-churn delete pod "$POD"

# Watch ReplicaSet recreate the pod and pass readiness probe
kubectl -n telecom-churn rollout status deployment/churn-api --timeout=90s
kubectl -n telecom-churn get pods -l app=churn-api
```

---

## 4. Rollback Procedures

### A. Immediate Kubernetes Rollback (< 30 seconds)

Use during an active incident to revert immediately to the previous working ReplicaSet:

```bash
# View rollout history
kubectl -n telecom-churn rollout history deployment/churn-api

# Roll back to the previous revision
kubectl -n telecom-churn rollout undo deployment/churn-api

# Confirm healthy rollout
kubectl -n telecom-churn rollout status deployment/churn-api --timeout=90s
```

### B. GitOps Rollback (Persistent)

Because Git is the source of truth, always follow an imperative rollback with a Git revert so Argo CD / future syncs do not re-apply the bad revision:

```bash
git log -n 5 --oneline
git revert <bad-commit-sha>
git push origin main
```

### C. Model-Only Rollback via MLflow Registry

The promotion gate preserves the prior model under the `@previous-production` alias:

```bash
PYTHONPATH=src .venv/bin/python -c "
from mlflow.tracking import MlflowClient
c = MlflowClient('sqlite:///mlflow.db')
prev = c.get_model_version_by_alias('telecom-churn-classifier', 'previous-production')
c.set_registered_model_alias('telecom-churn-classifier', 'production', prev.version)
print('Rolled back @production to v' + prev.version)
"
```

---

## 5. Incident Troubleshooting

| Symptom | Likely Cause | Diagnostic Command & Fix |
| --- | --- | --- |
| Pod stuck in `ImagePullBackOff` | Image not built in minikube's Docker daemon or wrong tag | Run `eval $(minikube docker-env) && docker build -t telecom-churn-service:local .` and verify `imagePullPolicy: IfNotPresent`. |
| `GET /ready` returns `503` | `models/production/model.joblib` missing or corrupted | Check `kubectl -n telecom-churn logs deploy/churn-api`. Re-run `make train && make promote` and rebuild image. |
| `CrashLoopBackOff` | Read-only filesystem write attempt or bad env var | Check `kubectl -n telecom-churn describe pod <pod>` and `kubectl -n telecom-churn logs <pod> --previous`. |
| Promotion gate rejects model | Candidate ROC-AUC below floor (`0.78`) or did not beat `@production + 0.005` | Expected safety behavior. Inspect MLflow metrics (`mlflow ui --backend-store-uri sqlite:///mlflow.db`) and improve features/hyperparameters. |
| Trivy fails in CI | Newly disclosed `HIGH`/`CRITICAL` CVE in base OS or Python package | Bump base image tag in `Dockerfile` or upgrade vulnerable package in `requirements.txt`. |


## Part 2 · Live Fault Diagnosis (Demo Day)

1. Simulate dependency failure by scaling down `ollama` or `churn-api` in `telecom-churn`.
2. Watch `agent_tool_calls_total{status="error"}` rise and `AgentHighErrorRate` fire in Prometheus/Grafana.
3. Open Tempo/Jaeger and locate the failed `trace_id` span (`tool.predict_churn` or `llm.ollama.chat`).
4. Restore the deployment replicas and confirm SLO recovery.
