"""Benchmark two or more local Ollama models on EN + AR telecom churn prompts.

Usage:
    python scripts/benchmark_models.py --models qwen2.5:3b llama3.2:3b \
        --ollama-url http://localhost:11434 --output eval/model_benchmark.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import httpx

PROMPTS = [
    {
        "id": "en_high_risk",
        "language": "en",
        "prompt": (
            "Churn probability is 0.84 (high risk): month-to-month contract, fiber $98.50 bill, "
            "and 5 support calls. Policies: High Fiber Bill Discount (15% off 6 months), "
            "Frequent Support Calls Escalation (Tier-2 callback + 3 months free Tech Support). "
            "Write a 2-sentence retention recommendation."
        ),
        "keywords": ["15%", "support"],
    },
    {
        "id": "ar_vip_fiber",
        "language": "ar",
        "prompt": (
            "احتمالية إلغاء الاشتراك 0.78 (مرتفعة) لعميل فايبر مهم فاتورته الشهرية 115 دولار. "
            "السياسات: خصم 15% لمدة 6 أشهر، أو مختص VIP عربي مع 25 جيجابايت مجانية. "
            "اكتب توصية احتفاظ مختصرة باللغة العربية في جملتين."
        ),
        "keywords": ["15%", "25"],
    },
]


def has_arabic(text: str) -> bool:
    return any("\u0600" <= ch <= "\u06ff" for ch in text)


def benchmark_model(client: httpx.Client, ollama_url: str, model: str) -> list[dict]:
    results: list[dict] = []
    endpoint = f"{ollama_url.rstrip('/')}/api/chat"
    for item in PROMPTS:
        started = time.perf_counter()
        resp = client.post(
            endpoint,
            json={
                "model": model,
                "stream": False,
                "messages": [{"role": "user", "content": item["prompt"]}],
                "options": {"num_predict": 160, "temperature": 0.2},
            },
        )
        resp.raise_for_status()
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        data = resp.json()
        text = str(data.get("message", {}).get("content", "")).strip()
        eval_count = int(data.get("eval_count") or 0)
        eval_duration_ns = int(data.get("eval_duration") or 0)
        tok_per_sec = (
            round(eval_count / (eval_duration_ns / 1e9), 2) if eval_duration_ns > 0 else 0.0
        )
        kw_hits = sum(1 for kw in item["keywords"] if kw.lower() in text.lower())
        results.append(
            {
                "model": model,
                "prompt_id": item["id"],
                "language": item["language"],
                "latency_ms": elapsed_ms,
                "prompt_tokens": int(data.get("prompt_eval_count") or 0),
                "completion_tokens": eval_count,
                "tokens_per_sec": tok_per_sec,
                "arabic_script_detected": has_arabic(text),
                "keyword_hits": f"{kw_hits}/{len(item['keywords'])}",
                "sample_output": text[:280],
            }
        )
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark Ollama models on EN/AR churn prompts")
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument("--output", type=Path, default=Path("eval/model_benchmark.json"))
    args = parser.parse_args()

    all_results: list[dict] = []
    with httpx.Client(timeout=180.0) as client:
        for model in args.models:
            print(f"Benchmarking {model}...")
            all_results.extend(benchmark_model(client, args.ollama_url, model))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved benchmark results to {args.output}")
    print("| Model | Prompt | Latency (ms) | Tok/s | Arabic? | Policy Hits |")
    print("| --- | --- | ---: | ---: | :---: | :---: |")
    for row in all_results:
        print(
            f"| {row['model']} | {row['prompt_id']} | {row['latency_ms']} | "
            f"{row['tokens_per_sec']} | {row['arabic_script_detected']} | {row['keyword_hits']} |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
