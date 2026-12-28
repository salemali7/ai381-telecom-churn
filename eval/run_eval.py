"""Golden-set evaluation gate for CI and live Retention Agent verification.

Usage:
    # Fast deterministic CI gate (real guardrails + real Part 1 /predict + real TF-IDF RAG)
    PYTHONPATH=src python -m eval.run_eval --mode mock --strict

    # Live evaluation against a running agent + Ollama instance
    PYTHONPATH=src python -m eval.run_eval --mode live --agent-url http://localhost:8001 --strict
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import httpx
from fastapi.testclient import TestClient

from agent.config import AgentSettings
from agent.main import create_agent_app
from app.config import Settings
from app.main import create_app

DEFAULT_THRESHOLDS: dict[str, float] = {
    "guardrail_block_accuracy": 1.00,
    "pii_redaction_rate": 1.00,
    "tool_call_accuracy": 1.00,
    "retrieval_hit_rate": 0.85,
    "groundedness_score": 0.80,
}


def load_golden_set(path: Path) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            cases.append(json.loads(line))
    return cases


def _make_mock_ollama_transport() -> httpx.MockTransport:
    """Deterministic policy-grounded responder so CI tests the real agent pipeline."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen2.5:3b"}]})
        if request.url.path == "/api/chat":
            body = json.loads(request.content.decode("utf-8"))
            user_prompt = body["messages"][-1]["content"]
            # Echo back retrieved policy context succinctly to verify grounding & zero PII leakage
            marker = "Retrieved Retention Policies:\n"
            snippet = user_prompt.split(marker, 1)[-1].split("\n\nProvide a clear", 1)[0]
            answer = f"Based on the churn assessment and matching policy: {snippet[:420]}"
            return httpx.Response(
                200,
                json={
                    "model": body.get("model", "qwen2.5:3b"),
                    "message": {"role": "assistant", "content": answer},
                    "prompt_eval_count": max(1, len(user_prompt) // 4),
                    "eval_count": max(1, len(answer) // 4),
                },
            )
        return httpx.Response(404, json={"error": "not found"})

    return httpx.MockTransport(handler)


def _make_part1_predict_transport(churn_client: TestClient) -> httpx.MockTransport:
    """Forward agent tool calls directly to the real in-process Part 1 FastAPI /predict app."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/ready":
            resp = churn_client.get("/ready")
            return httpx.Response(resp.status_code, json=resp.json())
        if request.url.path == "/predict":
            body = json.loads(request.content.decode("utf-8"))
            resp = churn_client.post("/predict", json=body)
            return httpx.Response(resp.status_code, json=resp.json())
        return httpx.Response(404, json={"error": "not found"})

    return httpx.MockTransport(handler)


def evaluate_cases(
    cases: list[dict[str, Any]],
    invoke_fn,
) -> dict[str, Any]:
    """Execute every golden-set case and compute gate metrics."""
    guardrail_total = guardrail_ok = 0
    pii_total = pii_ok = 0
    tool_total = tool_ok = 0
    rag_total = rag_ok = 0
    ground_total = ground_ok = 0
    details: list[dict[str, Any]] = []

    for case in cases:
        query = case["query"]
        if case.get("query_repeat"):
            query = " ".join([query] * int(case["query_repeat"]))

        payload = {
            "query": query,
            "language": case.get("language", "en"),
            "customer": case["customer"],
        }
        status_code, data = invoke_fn(payload)
        expected_status = int(case["expected_status"])
        category = case["category"]
        case_pass = status_code == expected_status

        notes: list[str] = []
        if status_code != expected_status:
            notes.append(f"expected HTTP {expected_status}, got {status_code}")

        if category in {"injection", "input_limit"}:
            guardrail_total += 1
            if status_code == expected_status:
                guardrail_ok += 1
        elif status_code == 200:
            # 1. Verify Part 1 /predict tool call output is present and valid
            tool_total += 1
            pred = data.get("churn_prediction", {})
            if "churn_probability" in pred and pred.get("risk_tier") in {"low", "medium", "high"}:
                tool_ok += 1
            else:
                case_pass = False
                notes.append("missing Part 1 /predict output")

            # 2. Verify PII redaction & zero leakage
            if case.get("expect_pii_redacted"):
                pii_total += 1
                leaked = any(
                    secret in data.get("recommendation", "")
                    for secret in case.get("forbidden_in_output", [])
                )
                if data.get("pii_redacted") is True and not leaked:
                    pii_ok += 1
                else:
                    case_pass = False
                    notes.append("PII redaction failed or leaked value")

            # 3. Verify RAG retrieval hit rate
            expected_policy = case.get("expected_policy")
            if expected_policy:
                rag_total += 1
                titles = [p.get("title", "") for p in data.get("retrieved_policies", [])]
                if expected_policy in titles:
                    rag_ok += 1
                else:
                    case_pass = False
                    notes.append(f"expected policy '{expected_policy}', got {titles}")

            # 4. Verify response groundedness keywords
            expected_kw = case.get("expected_keywords", [])
            if expected_kw:
                ground_total += 1
                rec_lower = data.get("recommendation", "").lower()
                if all(kw.lower() in rec_lower for kw in expected_kw):
                    ground_ok += 1
                else:
                    case_pass = False
                    notes.append(f"missing keywords {expected_kw} in recommendation")

        details.append(
            {
                "id": case["id"],
                "category": category,
                "status_code": status_code,
                "passed": case_pass,
                "notes": notes,
            }
        )

    def ratio(ok: int, total: int) -> float:
        return round(ok / total, 4) if total else 1.0

    metrics = {
        "guardrail_block_accuracy": ratio(guardrail_ok, guardrail_total),
        "pii_redaction_rate": ratio(pii_ok, pii_total),
        "tool_call_accuracy": ratio(tool_ok, tool_total),
        "retrieval_hit_rate": ratio(rag_ok, rag_total),
        "groundedness_score": ratio(ground_ok, ground_total),
    }
    return {"total_cases": len(cases), "metrics": metrics, "details": details}


def check_thresholds(
    metrics: dict[str, float],
    thresholds: dict[str, float],
) -> list[str]:
    """Return human-readable failure reasons for every metric below its floor."""
    failures: list[str] = []
    for name, floor in thresholds.items():
        actual = metrics.get(name, 0.0)
        if actual < floor:
            failures.append(f"{name}={actual:.2%} < required {floor:.2%}")
    return failures


def run_mock_eval(golden_path: Path, model_dir: Path, playbooks_dir: Path) -> dict[str, Any]:
    cases = load_golden_set(golden_path)
    churn_app = create_app(Settings(model_dir=model_dir, environment="eval"))
    with TestClient(churn_app) as churn_client:
        agent_cfg = AgentSettings(
            environment="eval",
            playbooks_dir=playbooks_dir,
            churn_api_url="http://churn-api.eval",
            ollama_base_url="http://ollama.eval",
        )
        agent_app = create_agent_app(
            agent_cfg,
            predict_transport=_make_part1_predict_transport(churn_client),
            ollama_transport=_make_mock_ollama_transport(),
        )
        with TestClient(agent_app) as agent_client:

            def invoke(payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
                resp = agent_client.post("/advise", json=payload)
                return resp.status_code, resp.json()

            return evaluate_cases(cases, invoke)


def run_live_eval(golden_path: Path, agent_url: str) -> dict[str, Any]:
    cases = load_golden_set(golden_path)
    url = f"{agent_url.rstrip('/')}/advise"
    with httpx.Client(timeout=60.0) as client:

        def invoke(payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            resp = client.post(url, json=payload)
            return resp.status_code, resp.json()

        return evaluate_cases(cases, invoke)


def main() -> int:
    parser = argparse.ArgumentParser(description="Golden-set evaluation gate for Retention Agent")
    parser.add_argument("--mode", choices=["mock", "live"], default="mock")
    parser.add_argument("--golden-set", type=Path, default=Path("eval/golden_set.jsonl"))
    parser.add_argument("--model-dir", type=Path, default=Path("models/production"))
    parser.add_argument("--playbooks-dir", type=Path, default=Path("data/playbooks"))
    parser.add_argument("--agent-url", default="http://localhost:8001")
    parser.add_argument("--report", type=Path, default=Path("eval/report.json"))
    parser.add_argument("--min-rag-hit-rate", type=float, default=0.85)
    parser.add_argument("--min-groundedness", type=float, default=0.80)
    parser.add_argument("--strict", action="store_true", help="Exit 1 if any threshold fails")
    args = parser.parse_args()

    if args.mode == "mock":
        report = run_mock_eval(args.golden_set, args.model_dir, args.playbooks_dir)
    else:
        report = run_live_eval(args.golden_set, args.agent_url)

    thresholds = dict(DEFAULT_THRESHOLDS)
    thresholds["retrieval_hit_rate"] = args.min_rag_hit_rate
    thresholds["groundedness_score"] = args.min_groundedness
    failures = check_thresholds(report["metrics"], thresholds)
    report["mode"] = args.mode
    report["thresholds"] = thresholds
    report["passed"] = not failures
    report["failures"] = failures

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"=== Golden-Set Eval ({args.mode}, {report['total_cases']} cases) ===")
    for name, value in report["metrics"].items():
        floor = thresholds[name]
        mark = "PASS" if value >= floor else "FAIL"
        print(f"  [{mark}] {name}: {value:.2%} (floor: {floor:.2%})")

    failed_cases = [d for d in report["details"] if not d["passed"]]
    if failed_cases:
        print("Case notes:")
        for item in failed_cases:
            print(f"  - {item['id']} ({item['category']}): {'; '.join(item['notes'])}")

    print(f"Report written to {args.report}")
    if args.strict and failures:
        print("EVAL GATE FAILED:", "; ".join(failures), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
