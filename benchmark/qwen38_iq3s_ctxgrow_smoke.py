#!/usr/bin/env python3
"""Exercise Qwen 3.8 MoE cache shrink and restore across a KV context grow."""

import argparse
import json
import time
import urllib.request


def request(base_url: str, model: str, prompt: str, max_tokens: int) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 42,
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
    return {
        "wall_seconds": time.perf_counter() - started,
        "prompt_tokens": result.get("usage", {}).get("prompt_tokens", 0),
        "completion_tokens": result.get("usage", {}).get("completion_tokens", 0),
        "finish_reason": result["choices"][0].get("finish_reason"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_url")
    parser.add_argument("model")
    parser.add_argument("output")
    parser.add_argument("--repeat", type=int, default=18_000, help="repetitions of a one-token word")
    args = parser.parse_args()

    long_prompt = " the" * args.repeat + "\nReturn one short word."
    result = {
        "label": "qwen38-iq3s-kv-grow-cache-resize-smoke",
        "settings": {"context": 32768, "kv": "bf16", "max_tokens_long": 1},
        "long_request": request(args.base_url, args.model, long_prompt, 1),
        "short_request_after_reset": request(args.base_url, args.model, "Reply with one word.", 4),
    }
    if result["long_request"]["prompt_tokens"] <= 16_384:
        raise SystemExit("long request did not cross the 16K initial KV mapping")
    with open(args.output, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
        file.write("\n")
    print(json.dumps(result, indent=2))
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
