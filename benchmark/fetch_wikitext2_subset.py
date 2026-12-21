#!/usr/bin/env python3
"""Fetch a fixed WikiText-2 raw test prefix for language-model PPL comparisons.

Source: Salesforce/wikitext, config wikitext-2-raw-v1, test split
(CC BY-SA 3.0 / GFDL; https://huggingface.co/datasets/Salesforce/wikitext).
The default 512-row prefix is checked against the SHA-256 recorded in SUPPORT.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import urllib.parse
import urllib.request


API = "https://datasets-server.huggingface.co/rows"
DEFAULT_ROWS = 512
DEFAULT_SHA256 = "db424fcfe3564037b4d9f538533a6ebffabddba862979520ef1b0f9ff2a62176"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS)
    args = parser.parse_args()
    if args.offset < 0 or args.rows < 1:
        parser.error("--offset must be nonnegative and --rows must be positive")

    texts: list[str] = []
    for offset in range(args.offset, args.offset + args.rows, 100):
        length = min(100, args.offset + args.rows - offset)
        query = urllib.parse.urlencode(
            {
                "dataset": "Salesforce/wikitext",
                "config": "wikitext-2-raw-v1",
                "split": "test",
                "offset": offset,
                "length": length,
            }
        )
        with urllib.request.urlopen(f"{API}?{query}", timeout=60) as response:
            payload = json.load(response)
        rows = payload.get("rows", [])
        if len(rows) != length:
            raise RuntimeError(f"expected {length} rows at offset {offset}, received {len(rows)}")
        texts.extend(row["row"]["text"] for row in rows)

    content = ("\n".join(texts) + "\n").encode("utf-8")
    digest = hashlib.sha256(content).hexdigest()
    if args.offset == 0 and args.rows == DEFAULT_ROWS and digest != DEFAULT_SHA256:
        raise RuntimeError(f"dataset prefix SHA-256 changed: {digest}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(content)
    print(f"rows={args.rows} offset={args.offset} bytes={len(content)} sha256={digest}")


if __name__ == "__main__":
    main()
