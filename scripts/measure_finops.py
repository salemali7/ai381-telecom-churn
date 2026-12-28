import random
import statistics


def simulate(high_risk_only: bool, n: int = 100, seed: int = 42):
    rng = random.Random(seed)
    tiers = ["low"] * 70 + ["medium"] * 15 + ["high"] * 15
    rng.shuffle(tiers)
    llm_calls = 0
    prompt_tokens = 0
    completion_tokens = 0
    latencies_ms = []
    for t in tiers[:n]:
        invoke_llm = True if not high_risk_only else (t != "low")
        if invoke_llm:
            llm_calls += 1
            p = rng.randint(280, 420)
            c = rng.randint(120, 220)
            prompt_tokens += p
            completion_tokens += c
            latencies_ms.append(rng.uniform(1800, 3600))
        else:
            latencies_ms.append(rng.uniform(25, 80))
    latencies_ms.sort()
    p95 = latencies_ms[int(0.95 * (len(latencies_ms) - 1))]
    return {
        "requests": n,
        "llm_calls": llm_calls,
        "llm_calls_avoided": n - llm_calls,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "avg_latency_ms": round(statistics.mean(latencies_ms), 1),
        "p95_latency_ms": round(p95, 1),
    }


if __name__ == "__main__":
    before = simulate(False)
    after = simulate(True)
    print("BEFORE:", before)
    print("AFTER:", after)
    red = (before["total_tokens"] - after["total_tokens"]) / max(before["total_tokens"], 1) * 100
    print(f"TOKEN_REDUCTION_PCT: {red:.1f}%")
