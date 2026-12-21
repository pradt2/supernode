#!/usr/bin/env python3
"""Run the fixed 4K Qwen 3.8 IQ3_S throughput holdout against Supernode."""

import argparse
import json
import time
import urllib.request


PROMPTS = [
    "In four concise sentences, discuss Hamlet's relationship with his mother after his father's death.",
    "Explain how the play-within-the-play affects Hamlet's confidence about Claudius, in four sentences.",
    "Describe the ghost's influence on Hamlet's understanding of revenge in four sentences.",
]
WARMUP = "Explain why the sky appears blue in four concise sentences."


def request(base_url: str, model: str, prompt: str, *, seed: int) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 96,
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 40,
        "seed": seed,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"},
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    with urllib.request.urlopen(req, timeout=3600) as response:
        result = json.load(response)
    wall_seconds = time.perf_counter() - started
    choice = result["choices"][0]
    return {
        "finish_reason": choice.get("finish_reason"),
        "completion_tokens": result.get("usage", {}).get("completion_tokens", 0),
        "wall_seconds": wall_seconds,
        "text": choice.get("message", {}).get("content", ""),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_url", help="server URL, such as http://127.0.0.1:8092")
    parser.add_argument("label")
    parser.add_argument("model")
    parser.add_argument("output")
    parser.add_argument("--runtime", default="Supernode Qwen4Exp / Qwen 3.8 IQ3_S")
    parser.add_argument("--revision", default="unknown")
    parser.add_argument("--context-capacity", type=int, default=4096)
    parser.add_argument("--kv", default="bf16")
    parser.add_argument("--vram-budget", default="unspecified")
    parser.add_argument("--drafter", default="shared Q8 MTP width 6")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    warmup = request(args.base_url, args.model, WARMUP, seed=args.seed)
    rows = [request(args.base_url, args.model, prompt, seed=args.seed) for prompt in PROMPTS]
    tokens = sum(row["completion_tokens"] for row in rows)
    wall_seconds = sum(row["wall_seconds"] for row in rows)
    result = {
        "label": args.label,
        "runtime": args.runtime,
        "revision": args.revision,
        "model": args.model,
        "settings": {
            "request_context_limit": 4096,
            "context_capacity": args.context_capacity,
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 40,
            "seed": args.seed,
            "max_tokens": 96,
            "reasoning": "off",
            "kv": args.kv,
            "vram_budget": args.vram_budget,
            "drafter": args.drafter,
        },
        "warmup": warmup,
        "rows": rows,
        "aggregate": {
            "completion_tokens": tokens,
            "api_wall_seconds": wall_seconds,
            "api_wall_tokens_per_second": tokens / wall_seconds if wall_seconds else 0.0,
        },
    }
    with open(args.output, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=2, ensure_ascii=False)
        file.write("\n")
    print(json.dumps(result["aggregate"], indent=2))
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
