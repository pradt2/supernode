#!/usr/bin/env python3
"""Run the fixed Inkling chat workload against an OpenAI-compatible endpoint."""

import argparse
import json
import re
import time
import urllib.request


SYSTEM = (
    "Write clear, literary English. Follow paragraph counts exactly. Each requested paragraph should have 4 sentences. "
    "Do not add titles, headings, numbering, bullet points, or commentary outside the requested paragraphs."
)
REQUESTS = [
    ("one", "Write exactly one paragraph about Hamlet, 4 sentences.", 1024, 1),
    ("three", "Continue our Hamlet discussion. Write exactly 3 paragraphs about Hamlet, each 4 sentences.", 2048, 3),
    ("twelve", "Continue our Hamlet discussion. Write exactly 12 paragraphs about Hamlet, each 4 sentences.", 8192, 12),
]


def quality(text: str, expected_paragraphs: int) -> dict:
    paragraphs = [part.strip() for part in text.strip().split("\n\n") if part.strip()]
    sentence_counts = [
        len(re.findall(r"[.!?](?:[\"'’”)]?)(?=\s|$)", paragraph)) for paragraph in paragraphs
    ]
    return {
        "paragraph_count": len(paragraphs),
        "sentence_counts": sentence_counts,
        "passed": len(paragraphs) == expected_paragraphs and sentence_counts == [4] * expected_paragraphs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_url", help="server base URL, such as http://127.0.0.1:8080")
    parser.add_argument("label", help="label saved in the result")
    parser.add_argument("model", help="model name sent to the API")
    parser.add_argument("output", help="path for the JSON result")
    parser.add_argument("--top-k", type=int, help="optional top-k sampling cutoff")
    parser.add_argument("--reasoning-off", action="store_true", help="disable model reasoning for a prose-only comparison")
    args = parser.parse_args()

    messages = [{"role": "system", "content": SYSTEM}]
    records = []
    for step, prompt, max_tokens, expected_paragraphs in REQUESTS:
        messages.append({"role": "user", "content": prompt})
        body = {
            "model": args.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.6,
            "top_p": 0.95,
            "seed": 42,
            "stream": False,
        }
        if args.top_k is not None:
            body["top_k"] = args.top_k
        if args.reasoning_off:
            body["chat_template_kwargs"] = {"enable_thinking": False, "reasoning_effort": "off"}
        request = urllib.request.Request(
            args.base_url.rstrip("/") + "/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        start = time.perf_counter()
        with urllib.request.urlopen(request, timeout=3600) as response:
            result = json.load(response)
        wall_seconds = time.perf_counter() - start
        choice = result["choices"][0]
        message = choice.get("message", {})
        text = message.get("content") or message.get("reasoning_content") or ""
        usage = result.get("usage", {})
        timings = result.get("timings", {})
        completion_tokens = usage.get("completion_tokens", 0)
        record = {
            "step": step,
            "prompt": prompt,
            "finish_reason": choice.get("finish_reason"),
            "text": text,
            "quality": quality(text, expected_paragraphs),
            "usage": usage,
            "timings": timings,
            "wall_seconds": wall_seconds,
            "wall_tokens_per_second": completion_tokens / wall_seconds if wall_seconds else None,
        }
        records.append(record)
        print(json.dumps({k: v for k, v in record.items() if k != "text"}, ensure_ascii=False), flush=True)

        messages.append({"role": "assistant", "content": text})

    output = {
        "label": args.label,
        "base_url": args.base_url,
        "config": {
            "context": 262144,
            "temperature": 0.6,
            "top_p": 0.95,
            "seed": 42,
            "vision": False,
            "top_k": args.top_k,
            "reasoning_off": args.reasoning_off,
        },
        "records": records,
    }
    with open(args.output, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=2, ensure_ascii=False)
        file.write("\n")
    print(f"SAVED {args.output}")


if __name__ == "__main__":
    main()
