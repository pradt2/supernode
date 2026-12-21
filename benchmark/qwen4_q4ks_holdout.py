#!/usr/bin/env python3
"""Run a fixed Qwen4 generation holdout against an OpenAI-compatible API."""

import argparse
import json
import time
import urllib.request
from pathlib import Path


PROMPTS = [
    "In four concise sentences, discuss Hamlet's relationship with his mother after his father's death.",
    "Explain how the play-within-the-play affects Hamlet's confidence about Claudius, in four sentences.",
    "Describe the ghost's influence on Hamlet's understanding of revenge in four sentences.",
]
WARMUP = "Explain why the sky appears blue in four concise sentences."


def request(base_url: str, model: str, prompt: str, *, seed: int, max_tokens: int) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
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
        "prompt_tokens": result.get("usage", {}).get("prompt_tokens", 0),
        "completion_tokens": result.get("usage", {}).get("completion_tokens", 0),
        "wall_seconds": wall_seconds,
        "timings": result.get("timings", {}),
        "text": choice.get("message", {}).get("content", ""),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_url", help="API root, such as http://127.0.0.1:8126")
    parser.add_argument("label")
    parser.add_argument("model")
    parser.add_argument("output", type=Path)
    parser.add_argument("--runtime", required=True)
    parser.add_argument(
        "--model-label", default="Qwen4-35B-A3B ISTA-DAS GSQ-RCO Q4_K_S"
    )
    parser.add_argument("--revision", default="unknown")
    parser.add_argument("--drafter", default="unknown")
    parser.add_argument("--kv", default="int8")
    parser.add_argument("--vram-budget", default="auto")
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.repeat < 1 or args.max_tokens < 1:
        parser.error("--repeat and --max-tokens must be positive")

    rows = []
    for repetition in range(args.repeat):
        warmup = request(args.base_url, args.model, WARMUP, seed=args.seed, max_tokens=args.max_tokens)
        measured = [request(args.base_url, args.model, prompt, seed=args.seed, max_tokens=args.max_tokens)
                    for prompt in PROMPTS]
        rows.append({"repetition": repetition + 1, "warmup": warmup, "requests": measured})

    measured = [request_row for repetition in rows for request_row in repetition["requests"]]
    tokens = sum(row["completion_tokens"] for row in measured)
    wall_seconds = sum(row["wall_seconds"] for row in measured)
    result = {
        "label": args.label,
        "hardware": "workstation-01 / single RTX 4090",
        "runtime": args.runtime,
        "revision": args.revision,
        "model": args.model_label,
        "settings": {
            "context": args.context,
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 40,
            "seed": args.seed,
            "max_tokens": args.max_tokens,
            "reasoning": "off",
            "kv": args.kv,
            "vram_budget": args.vram_budget,
            "drafter": args.drafter,
            "repetitions": args.repeat,
        },
        "prompts": PROMPTS,
        "repetitions": rows,
        "aggregate": {
            "completion_tokens": tokens,
            "api_wall_seconds": wall_seconds,
            "api_wall_tokens_per_second": tokens / wall_seconds if wall_seconds else 0.0,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result["aggregate"], indent=2))
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
