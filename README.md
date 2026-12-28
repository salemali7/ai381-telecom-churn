# Telecom Customer Churn Prediction & Retention Agent

**AI381 · Machine Learning Operations · Project Part 1 & Part 2 (Group 27)**

A production-grade Machine Learning platform combining:
- **Part 1 (`src/app/`, `src/ml/`)**: FastAPI + scikit-learn churn prediction service, MLflow promotion gate, hardened Docker image, GitHub Actions CI, and Kubernetes/GitOps manifests.
- **Part 2 (`src/agent/`, `eval/`, `data/playbooks/`)**: A bilingual (EN/AR) **LLM Retention Agent** powered by **Ollama (`qwen2.5:3b`)**, calling Part 1 `/predict` as a tool, grounded by local TF-IDF RAG over retention playbooks, protected by input/PII/prompt-injection guardrails, gated by a 20-case golden-set evaluation in CI, and instrumented with OpenTelemetry + Prometheus.

---

## Group 27 Work Division (Part 2: 65% / 35%)

| Owner | Share | Scope |
| :--- | ---: | :--- |
| **Student 1 (Salem)** | **65%** | Ollama serving (`k8s/ollama/`, `docker-compose.yml`), Retention Agent (`src/agent/`), Guardrails (`input_limit`, PII redaction, EN/AR injection), TF-IDF RAG (`data/playbooks/`), Golden-set CI eval gate (`eval/`, `.github/workflows/ci.yml`), Model-Selection Memo (`docs/MODEL_SELECTION.md`), OTel/Prometheus hooks, Part 2 Architecture Diagram |
| **Student 2** | **35%** | Argo CD wiring of full stack, Tempo/Jaeger + Prometheus + Grafana dashboard (golden signals, tokens, drift) + SLO alert, FinOps `COST.md` with measured before/after (`AGENT_HIGH_RISK_ONLY_LLM=true`), `docs/RUNBOOK.md` |

---

## Quick Start

### 1. Part 1 Churn API + Part 2 Retention Agent (Docker Compose)

```bash
# Start Part 1 churn-api (:8000) and Part 2 retention-agent (:8001)
docker compose up --build -d

# Short on disk/RAM inside minikube? Run Ollama next to the cluster via Docker Compose:
docker compose --profile llm up -d ollama
docker exec -it telecom-ollama ollama pull qwen2.5:3b
```

> **Why Ollama supports both Minikube & Docker Compose:**
> Manifests for in-cluster Ollama live in [`k8s/ollama/`](k8s/ollama/) for Argo CD GitOps deployment. When a developer laptop is short on RAM or free disk space (e.g., our dev box had **3.9 GB free on `/`**), running Ollama with `docker compose --profile llm up -d ollama` avoids exhausting the minikube VM disk while preserving identical HTTP APIs (`http://localhost:11434`).

### 2. Call the Retention Agent (`POST /advise`)

```bash
curl -X POST http://localhost:8001/advise \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Customer called support 5 times about high fiber bills. Suggest retention offer.",
    "language": "en",
    "customer": {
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
    }
  }'
```

---

## Architecture

See the full Part 1 + Part 2 architecture diagram and request trace in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

```mermaid
flowchart LR
    Client[Client / Eval CI] --> Agent[Retention Agent :8001<br/>Guardrails + RAG + OTel]
    Agent -->|POST /predict| ChurnAPI[Part 1 Churn API :8000]
    Agent -->|POST /api/chat| Ollama[Ollama :11434<br/>qwen2.5:3b]
    Agent -.->|/metrics| Prom[Prometheus + Grafana]
    Agent -.->|OTLP| Tempo[Tempo / Jaeger]
```

---

## Key Documentation & Artifacts

- **Architecture Diagram**: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- **Model-Selection Memo (`qwen2.5:3b` vs `llama3.2:3b` vs `gemma2:2b`)**: [docs/MODEL_SELECTION.md](docs/MODEL_SELECTION.md)
- **Student 1 Video Script & Post-Finish Checklist**: [docs/VIDEO_SCRIPT_STUDENT1.md](docs/VIDEO_SCRIPT_STUDENT1.md)
- **Cost Analysis (FinOps)**: [COST.md](COST.md)
- **Operations Runbook**: [docs/RUNBOOK.md](docs/RUNBOOK.md)
- **Retention Playbooks (RAG Corpus)**: [data/playbooks/retention_playbooks.md](data/playbooks/retention_playbooks.md)
- **Golden-Set Evaluation**: [eval/golden_set.jsonl](eval/golden_set.jsonl) & [eval/run_eval.py](eval/run_eval.py)

---

## API Endpoints

### Part 1 — Churn Prediction API (`:8000`)
| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health`, `/ready` | Liveness and readiness probes |
| `GET` | `/model/info` | Promoted model metadata and metrics |
| `POST` | `/predict`, `/predict/batch` | Single and batch churn predictions |
| `GET` | `/metrics` | Prometheus metrics |

### Part 2 — Retention Agent (`:8001`)
| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health`, `/ready` | Liveness and readiness (checks Ollama, Churn API & playbooks) |
| `POST` | `/advise` | Guardrails → `/predict` tool → RAG → Ollama LLM → traced recommendation |
| `GET` | `/metrics` | Golden signals, token usage, guardrail blocks, tool calls, churn drift |

---

## Local Verification & Evaluation

```bash
# Lint, SAST, tests (Part 1 + Agent + Guardrails)
.venv/bin/ruff check src tests eval scripts
.venv/bin/bandit -r src -c pyproject.toml
.venv/bin/pytest --cov=src --cov-report=term-missing

# Golden-set evaluation gate (CI mode)
PYTHONPATH=src .venv/bin/python -m eval.run_eval --mode mock --strict

# Live benchmark of two Ollama models
python scripts/benchmark_models.py --models qwen2.5:3b llama3.2:3b --ollama-url http://localhost:11434

# Validate Kubernetes manifests
kubectl kustomize k8s/ > /dev/null
kubectl kustomize k8s/ollama/ > /dev/null
kubectl kustomize k8s/agent/ > /dev/null
```
