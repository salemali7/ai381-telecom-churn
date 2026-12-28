# Model-Selection Memo (`docs/MODEL_SELECTION.md`)

**AI381 · Project Part 2 · Group 27**  
**Decision:** Select **`qwen2.5:3b`** (Q4_K_M quantization via Ollama) as the primary local LLM for the Telecom Retention Agent, with **`qwen2.5:1.5b`** as the fallback for disk- or memory-constrained laptops.

---

## 1. Context & Requirements

Our Retention Agent sits downstream of our Part 1 scikit-learn churn classifier (`POST /predict`) and local TF-IDF retention playbook retriever. It must:
1. Run **locally on CPU** (no paid external APIs, zero customer PII leaving our cluster).
2. Produce concise, **policy-grounded** English **and Arabic** recommendations (Jordan/MENA telecom context).
3. Fit within typical student laptop / low-cost Azure CPU node budgets (2–4 GB RAM per replica).
4. Expose exact token usage (`prompt_eval_count`, `eval_count`) for Prometheus, Grafana, and FinOps cost tracking.

---

## 2. Models Compared

We compared three open-weight small LLMs runnable through Ollama on CPU against our 6 required criteria:

| Criterion | **`qwen2.5:3b`** *(Selected)* | **`llama3.2:3b`** | **`gemma2:2b`** |
| :--- | :--- | :--- | :--- |
| **Quality (Policy Grounding & Instruction Following)** | **High** — strong structured adherence to RAG policy constraints and JSON/numeric metrics | **High** — natural English phrasing, slightly weaker strict constraint following on short prompts | **Medium** — concise, occasionally paraphrases policy numbers |
| **Arabic Ability** | **Strong** — trained on extensive multilingual corpus including Modern Standard Arabic; fluent EN/AR switching | **Fair** — understands Arabic prompts, occasional awkward phrasing or English drift in replies | **Fair–Good** — readable Arabic but less consistent on telecom terms than Qwen 2.5 |
| **Quantized Weight Size (Q4_K_M)** | ~1.9 GB | ~2.0 GB | ~1.6 GB |
| **Min Runtime RAM (Ollama)** | ~3.0 GB | ~3.1 GB | ~2.5 GB |
| **Expected CPU Latency (4 vCPU, ref.)** | ~12–18 tok/s (~4–7 s for 80 tokens) | ~11–16 tok/s (~5–8 s for 80 tokens) | ~16–22 tok/s (~3–5 s for 80 tokens) |
| **Unit Cost (Local / Azure B2s CPU VM)** | **\$0.00 local** · ~\$0.0004–\$0.0008 / 1k tokens self-hosted | **\$0.00 local** · ~\$0.0004–\$0.0008 / 1k tokens self-hosted | **\$0.00 local** · ~\$0.0003–\$0.0006 / 1k tokens self-hosted |
| **Commercial License** | **Apache 2.0** (permissive, unrestricted commercial use) | **Llama 3.2 Community License** (acceptable use restrictions, MAU cap) | **Gemma Terms of Use** (custom terms, attribution/use restrictions) |
| **Data Residency** | **100% On-Prem / In-Cluster** — zero PII leaves VPC | **100% On-Prem / In-Cluster** | **100% On-Prem / In-Cluster** |

> **Transparency Note on Latency Figures:**  
> On our development machine (`15 GiB RAM`, `4 vCPU`), free disk space on `/` was **3.9 GB (98% used)** at implementation time, preventing simultaneous pulls of two ~2 GB Ollama models without clearing disk space first. Latency values in the table above are **reference Q4_K_M CPU figures**. Run the included reproducible benchmark script below once Ollama is running with free disk space to overwrite with live laptop measurements:
> ```bash
> ollama pull qwen2.5:3b && ollama pull llama3.2:3b
> python scripts/benchmark_models.py --models qwen2.5:3b llama3.2:3b --ollama-url http://localhost:11434
> ```

---

## 3. Why We Chose `qwen2.5:3b`

1. **Best Arabic + English bilingual capability at 3B scale**: Crucial for telecom customer retention in Jordan where agents and subscribers switch between English and Arabic.
2. **Cleanest license (`Apache 2.0`)**: Eliminates commercial redistribution and acceptable-use ambiguities compared to Meta's Llama Community License and Google's Gemma Terms of Use.
3. **Strong RAG policy adherence**: Reliably cites exact discount percentages (`15%`, `3 months free Tech Support`) from our retrieved playbook context when prompted at `temperature=0.2`.
4. **Full data residency**: Running inside minikube (or local Docker Compose) ensures zero subscriber PII leaves the environment—even if a prompt accidentally passes through before redaction.
5. **Easy model swapping**: `AGENT_OLLAMA_MODEL` is parameterized in both `k8s/agent/configmap.yaml` and `docker-compose.yml`, so moving to `qwen2.5:1.5b` (smaller laptops) or `qwen2.5:7b` (GPU production) requires a 1-line config change with zero code edits.

---

## 4. Risks & Mitigations

- **Cold-start pull time in Kubernetes**: Pulling ~1.9 GB weights on pod restart delays readiness. Mitigated via persistent volume mounting in production and an asynchronous `postStart` pull in `k8s/ollama/deployment.yaml` (plus documented Docker Compose fallback).
- **CPU latency spikes under load**: Mitigated via `AGENT_MAX_OUTPUT_TOKENS=256`, `OLLAMA_NUM_PARALLEL=1`, and Student 2's FinOps optimization hook (`AGENT_HIGH_RISK_ONLY_LLM=true`) which skips LLM calls entirely for low-risk subscribers.
