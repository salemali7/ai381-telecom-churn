.PHONY: help setup train promote test lint security run up down k8s-deploy k8s-status k8s-test-recovery

PYTHON := .venv/bin/python
PYTEST := .venv/bin/pytest
RUFF := .venv/bin/ruff
BANDIT := .venv/bin/bandit
UVICORN := .venv/bin/uvicorn

help:
	@echo "AI381 Telecom Churn ML Service - Common Commands"
	@echo "  make setup             Create virtualenv and install dependencies"
	@echo "  make train             Train baseline & challenger models in MLflow"
	@echo "  make promote           Run MLflow promotion gate and export production model"
	@echo "  make test              Run automated test suite with coverage"
	@echo "  make lint              Run Ruff linter"
	@echo "  make security          Run Bandit SAST security scan"
	@echo "  make run               Start FastAPI locally with uvicorn"
	@echo "  make up                One-command start via Docker Compose"
	@echo "  make down              Stop Docker Compose stack"
	@echo "  make k8s-deploy        Build image in minikube and apply GitOps manifests"
	@echo "  make k8s-status        Inspect pods, service, HPA, and probes in minikube"
	@echo "  make k8s-test-recovery Delete one pod and watch Kubernetes self-heal"

setup:
	python3 -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -r requirements-dev.txt

train:
	PYTHONPATH=src $(PYTHON) -m ml.train --model-type logistic_regression
	PYTHONPATH=src $(PYTHON) -m ml.train --model-type gradient_boosting

promote:
	PYTHONPATH=src $(PYTHON) -m ml.promote --min-roc-auc 0.78 --min-f1 0.55 --min-improvement 0.005

test:
	$(PYTEST) --cov=src --cov-report=term-missing

lint:
	$(RUFF) check src tests

security:
	$(BANDIT) -r src -c pyproject.toml

run:
	PYTHONPATH=src $(UVICORN) app.main:app --host 0.0.0.0 --port 8000 --reload

up:
	docker compose up --build -d
	@echo "Service running at http://localhost:8000 (docs: http://localhost:8000/docs)"

down:
	docker compose down

k8s-deploy:
	eval $$(minikube docker-env) && docker build -t telecom-churn-service:local .
	kubectl apply -k k8s/
	kubectl -n telecom-churn rollout status deployment/churn-api --timeout=120s

k8s-status:
	kubectl -n telecom-churn get pods,svc,hpa,pdb -o wide

k8s-test-recovery:
	@POD=$$(kubectl -n telecom-churn get pods -l app=churn-api -o jsonpath='{.items[0].metadata.name}'); \
	echo "Deleting pod $$POD to test self-healing..."; \
	kubectl -n telecom-churn delete pod $$POD; \
	kubectl -n telecom-churn rollout status deployment/churn-api --timeout=90s; \
	kubectl -n telecom-churn get pods -l app=churn-api

