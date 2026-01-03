#!/usr/bin/env python3
"""
Synthetic test harness for continuous batching.

Usage:
    uv run python scripts/test_continuous_batching.py --scenario simultaneous
    uv run python scripts/test_continuous_batching.py --scenario staggered --stagger-ms 500
    uv run python scripts/test_continuous_batching.py --num-requests 5 --prompt-tokens 500
"""

import argparse
import asyncio
import json
import time
from dataclasses import dataclass

import aiohttp

API_BASE = "http://172.16.12.20:52415"


@dataclass
class RequestResult:
    request_id: int
    time_to_first_token_ms: float
    total_time_ms: float
    token_count: int
    prompt_tokens: int
    content: str  # Actual generated text


def generate_deterministic_prompts(n: int, tokens: int, seed: int) -> list[str]:
    """Generate reproducible prompts of consistent length."""
    # Use a fixed text corpus - Lorem ipsum style but longer
    base_text = "The quick brown fox jumps over the lazy dog. " * 100

    prompts = []
    for i in range(n):
        # Each prompt is unique but deterministic
        prompt = f"Request {i} (seed={seed}). Please summarize the following text in detail:\n\n{base_text[: tokens * 4]}"
        prompts.append(prompt)
    return prompts


async def send_chat_completion(
    session: aiohttp.ClientSession,
    prompt: str,
    max_tokens: int,
    request_id: int,
    model: str = "default",
) -> RequestResult:
    """Send a streaming chat completion request and measure timing."""
    start_time = time.perf_counter()
    first_token_time: float | None = None
    token_count = 0
    prompt_tokens = len(prompt) // 4  # Rough estimate
    content_parts: list[str] = []

    async with session.post(
        f"{API_BASE}/v1/chat/completions",
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "stream": True,
        },
        timeout=aiohttp.ClientTimeout(total=300),
    ) as response:
        async for line in response.content:
            line_str = line.decode("utf-8").strip()
            if line_str.startswith("data: "):
                data = line_str[6:]
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                    content = chunk.get("choices", [{}])[0].get("delta", {}).get("content")
                    if content:
                        if first_token_time is None:
                            first_token_time = time.perf_counter()
                        token_count += 1
                        content_parts.append(content)
                except json.JSONDecodeError:
                    pass

    end_time = time.perf_counter()

    return RequestResult(
        request_id=request_id,
        time_to_first_token_ms=(first_token_time - start_time) * 1000 if first_token_time else 0,
        total_time_ms=(end_time - start_time) * 1000,
        token_count=token_count,
        prompt_tokens=prompt_tokens,
        content="".join(content_parts),
    )


async def test_concurrent_requests(
    num_requests: int = 3,
    stagger_ms: float = 0,
    prompt_tokens: int = 1000,
    max_tokens: int = 100,
    seed: int = 42,
    model: str = "default",
) -> list[RequestResult]:
    """Run concurrent requests with optional staggering."""
    prompts = generate_deterministic_prompts(num_requests, prompt_tokens, seed)

    async with aiohttp.ClientSession() as session:
        tasks = []
        for i, prompt in enumerate(prompts):
            if i > 0 and stagger_ms > 0:
                await asyncio.sleep(stagger_ms / 1000)
            tasks.append(
                asyncio.create_task(
                    send_chat_completion(session, prompt, max_tokens, request_id=i, model=model)
                )
            )

        results = await asyncio.gather(*tasks)

    return list(results)


async def verify_cluster_health() -> bool:
    """Check if the cluster is ready."""
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(f"{API_BASE}/v1/models", timeout=aiohttp.ClientTimeout(total=10)) as response:
                return response.status == 200
    except Exception as e:
        print(f"Cluster health check failed: {e}")
        return False


def print_results(results: list[RequestResult], scenario: str):
    """Print formatted results."""
    print(f"\n{'=' * 60}")
    print(f"Scenario: {scenario}")
    print(f"{'=' * 60}")

    total_tokens = sum(r.token_count for r in results)
    total_time = max(r.total_time_ms for r in results)

    print(f"\nPer-request metrics:")
    print(f"{'ID':<4} {'TTFT (ms)':<12} {'Total (ms)':<12} {'Tokens':<8} {'Prompt toks':<12}")
    print("-" * 52)
    for r in results:
        print(f"{r.request_id:<4} {r.time_to_first_token_ms:<12.1f} {r.total_time_ms:<12.1f} {r.token_count:<8} {r.prompt_tokens:<12}")

    print(f"\nAggregate metrics:")
    print(f"  Total tokens generated: {total_tokens}")
    print(f"  Wall clock time: {total_time:.1f} ms")
    print(f"  Throughput: {total_tokens / (total_time / 1000):.1f} tokens/sec")
    print(f"  Avg TTFT: {sum(r.time_to_first_token_ms for r in results) / len(results):.1f} ms")

    print(f"\nGenerated content (first 200 chars each):")
    print("-" * 60)
    for r in results:
        preview = r.content[:200].replace("\n", " ")
        if len(r.content) > 200:
            preview += "..."
        print(f"[{r.request_id}] {preview}")


async def main():
    parser = argparse.ArgumentParser(description="Test continuous batching")
    parser.add_argument(
        "--scenario", choices=["baseline", "simultaneous", "staggered", "sustained"], default="simultaneous"
    )
    parser.add_argument("--num-requests", type=int, default=3)
    parser.add_argument("--stagger-ms", type=float, default=500)
    parser.add_argument("--prompt-tokens", type=int, default=500)
    parser.add_argument("--max-tokens", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", type=str, default="default")
    parser.add_argument("--output", type=str, help="Output JSON file")
    args = parser.parse_args()

    print("Checking cluster health...")
    if not await verify_cluster_health():
        print("Cluster is not healthy. Make sure EXO is running.")
        return
    print("Cluster is healthy.\n")

    # Configure based on scenario
    if args.scenario == "baseline":
        num_requests = 1
        stagger_ms = 0
    elif args.scenario == "simultaneous":
        num_requests = args.num_requests
        stagger_ms = 0
    elif args.scenario == "staggered":
        num_requests = args.num_requests
        stagger_ms = args.stagger_ms
    elif args.scenario == "sustained":
        num_requests = 10
        stagger_ms = 200

    print(f"Running {num_requests} requests with {stagger_ms}ms stagger...")

    results = await test_concurrent_requests(
        num_requests=num_requests,
        stagger_ms=stagger_ms,
        prompt_tokens=args.prompt_tokens,
        max_tokens=args.max_tokens,
        seed=args.seed,
        model=args.model,
    )

    print_results(results, args.scenario)

    if args.output:
        output_data = {
            "scenario": args.scenario,
            "config": {
                "num_requests": num_requests,
                "stagger_ms": stagger_ms,
                "prompt_tokens": args.prompt_tokens,
                "max_tokens": args.max_tokens,
                "seed": args.seed,
            },
            "results": [
                {
                    "request_id": r.request_id,
                    "ttft_ms": r.time_to_first_token_ms,
                    "total_ms": r.total_time_ms,
                    "tokens": r.token_count,
                    "prompt_tokens": r.prompt_tokens,
                }
                for r in results
            ],
        }
        with open(args.output, "w") as f:
            json.dump(output_data, f, indent=2)
        print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    asyncio.run(main())
