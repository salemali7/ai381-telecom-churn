# System Architecture (Part 1 + Part 2)

This document describes the complete **AI381 Group 27** architecture spanning **Part 1** (Telecom Customer Churn ML Service) and **Part 2** (LLM Retention Agent, Guardrails, Golden-Set Evaluation, Observability, GitOps & FinOps).

---

## High-Level Part 2 Architecture Diagram

```mermaid
flowchart TB
    Client[Client / Demo / Eval CI]

    subgraph S1["Student 1 (65%) — AI Core, Guardrails, Serving & Eval Gate"]
        Agent["Retention Agent (FastAPI :8001)<br/>src/agent/main.py"]
        Guard["Guardrails<br/>Input Limits + PII Redaction<br/>+ EN/AR Prompt-Injection Block"]
        RAG["Local TF-IDF RAG Retriever<br/>data/playbooks/retention_playbooks.md"]
        Tool["ChurnPredictTool<br/>HTTP POST /predict"]
        Ollama["Ollama LLM Server (:11434)<br/>qwen2.5:3b (Apache 2.0)"]
        EvalCI["CI Golden-Set Eval Gate<br/>eval/run_eval.py + 20 cases<br/>.github/workflows/ci.yml"]
        Memo["Model-Selection Memo<br/>docs/MODEL_SELECTION.md"]
    end

    subgraph P1["Part 1 Foundation — ML Service"]
        ChurnAPI["Churn Prediction API (:8000)<br/>src/app/main.py<br/>HistGradientBoosting + MLflow @production"]
    end

    subgraph S2["Student 2 (35%) — Observability, GitOps, SLO & FinOps"]
        Argo["Argo CD Application<br/>gitops/argocd-application.yaml"]
        Prom["Prometheus + Grafana<br/>Golden Signals, Tokens, Drift<br/>+ SLO Alert"]
        Tempo["OTLP Trace Backend<br/>Tempo / Jaeger"]
        FinOps["FinOps Report (COST.md)<br/>Measured before/after:<br/>AGENT_HIGH_RISK_ONLY_LLM"]
    end

    Client -->|"POST /advise"| Agent
    Agent --> Guard --> Tool -->|"POST /predict"| ChurnAPI
    Tool --> RAG -->|"POST /api/chat"| Ollama
    Ollama --> Agent --> Client

    Agent -.->|"OTLP spans<br/>(guardrails, tool, rag, llm)"| Tempo
    Agent -.->|"/metrics<br/>(latency, tokens, blocks, drift)"| Prom
    ChurnAPI -.->|"/metrics"| Prom
    EvalCI -.->|"Blocks PR on regression"| Agent
    Argo -.->|"Reconciles k8s/"| Agent
    Argo -.->|"Reconciles k8s/ollama/"| Ollama
    Argo -.->|"Reconciles k8s/"| ChurnAPI
```

---

## Component Responsibilities (One-Sentence Summary)

| Owner | Component | Location | Responsibility |
| :--- | :--- | :--- | :--- |
| **Part 1** | **Churn Prediction API** | `src/app/`, `models/production/` | Serves our MLflow-promoted scikit-learn churn classifier via `/predict` with Prometheus metrics and Kubernetes HA. |
| **Student 1** | **Ollama LLM Server** | `k8s/ollama/`, `docker-compose.yml` | Serves `qwen2.5:3b` locally on CPU so zero customer PII leaves our cluster. |
| **Student 1** | **Guardrails** | `src/agent/guardrails.py` | Enforces input length/token limits, blocks EN/AR prompt injections (`422`), and redacts PII before RAG/LLM calls. |
| **Student 1** | **Retention Agent & Tool Calling** | `src/agent/main.py`, `tools.py`, `llm_client.py` | Orchestrates guardrails, calls Part 1 `/predict`, retrieves playbook context, invokes Ollama, and emits OTel + Prometheus telemetry. |
| **Student 1** | **TF-IDF Playbook RAG** | `src/agent/rag.py`, `data/playbooks/` | Grounds LLM answers in official retention policies with bilingual Arabic-to-English query expansion and zero vector DB overhead. |
| **Student 1** | **Golden-Set CI Eval Gate** | `eval/`, `.github/workflows/ci.yml` | Runs 20 deterministic cases (RAG, tools, PII, injection, limits) on every PR and fails CI if quality regresses. |
| **Student 1** | **Model-Selection Memo** | `docs/MODEL_SELECTION.md`, `scripts/benchmark_models.py` | Compares `qwen2.5:3b`, `llama3.2:3b`, and `gemma2:2b` across quality, Arabic ability, latency, cost, license, and data residency. |
| **Student 2** | **GitOps & Argo CD** | `gitops/`, `k8s/` | Syncs cluster manifests continuously from `main` with self-healing reconciliation. |
| **Student 2** | **Tracing, Grafana & SLO** | `k8s/monitoring/`, `monitoring/grafana/` | Visualizes golden signals, token usage, churn drift, distributed traces, and SLO burn/latency alerts. |
| **Student 2** | **FinOps Cost Report** | `COST.md` | Measures unit costs and before/after savings using the `AGENT_HIGH_RISK_ONLY_LLM` optimization hook. |

---

## End-to-End Request Flow (`POST /advise`)

1. A caller sends `POST /advise` with a natural-language retention `query`, `language` (`en`/`ar`/`auto`), and `customer` features.
2. **Guardrails** check length/token limits (`400` if exceeded), scan for EN/AR prompt-injection patterns (`422` if blocked), and redact emails, phone numbers, credit cards, and national IDs in place.
3. **`ChurnPredictTool`** calls the **Part 1 `/predict`** endpoint (1 retry on transient 5xx) and records the `tool.predict_churn` span plus the `agent_predicted_churn_probability` drift histogram.
4. **`PlaybookRetriever`** runs bilingual TF-IDF similarity over `data/playbooks/retention_playbooks.md` to pull the top-2 matching retention policies (`rag.retrieve` span).
5. If `AGENT_HIGH_RISK_ONLY_LLM=true` and `risk_tier == "low"`, the agent returns a deterministic policy response immediately (`0` LLM tokens — Student 2's FinOps optimization).
6. Otherwise, **`OllamaClient`** calls `POST /api/chat` on `qwen2.5:3b`, records exact `prompt_tokens`/`completion_tokens` in Prometheus and the `llm.ollama.chat` span, and returns a structured `AgentResponse` including `trace_id`.

---

## Key Engineering Decisions & Trade-Offs

1. **In-memory TF-IDF RAG vs. external vector database (Chroma/Qdrant)**:
   - *Why*: Zero extra RAM/disk overhead, deterministic retrieval scores for CI evals, and sub-millisecond latency for curated telecom playbooks.
   - *Trade-off*: Does not capture deep semantic paraphrases out of the box (mitigated with explicit Arabic-to-English domain keyword bridging).
2. **Ollama CPU serving vs. vLLM**:
   - *Why*: Simpler local setup, tiny binary footprint, exact `prompt_eval_count`/`eval_count` reporting, and built-in model management on student laptops.
   - *Trade-off*: Lower peak concurrent throughput than vLLM on GPU clusters; mitigated by `OLLAMA_NUM_PARALLEL=1` and the high-risk-only LLM gate.
3. **Deterministic `--mode mock` golden-set gate in GitHub Actions + `--mode live` for Ollama**:
   - *Why*: Standard GitHub Actions runners lack GPUs and pulling a 2 GB model on every PR takes minutes; `--mode mock` still runs the **real** guardrails, **real** Part 1 `/predict` model, and **real** TF-IDF retriever in < 5 seconds and blocks regressions reliably.
4. **Hardened separate `retention-agent` microservice (`:8001`)**:
   - *Why*: Clean separation from Part 1 (`:8000`), independent scaling/rollback, and clear Student 1 vs. Student 2 ownership.
