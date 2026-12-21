#!/usr/bin/env python3
"""Pool repeated JSON results produced by the Qwen 3.8 holdout harness.

Example:
  python3 benchmark/aggregate_holdouts.py --label qwen38-vram-sweep \
      --output benchmark/results/qwen38-vram-sweep.json run20a.json run20b.json run21a.json run21b.json

To compare revisions of the same model, add --compare-revisions and pass an
explicit --model label if server-side API model IDs differ between runs.

Runs are grouped by their full settings object. The output keeps each run's
rate and source hash while calculating pooled throughput from total tokens and
total wall time, so individual raw files can stay in the lab.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


WORKLOAD_KEYS = (
    "request_context_limit",
    "context_capacity",
    "temperature",
    "top_p",
    "top_k",
    "seed",
    "max_tokens",
    "reasoning",
    "kv",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_run(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as source:
        run = json.load(source)
    if not isinstance(run, dict) or not isinstance(run.get("settings"), dict):
        raise ValueError(f"{path}: expected an object with a settings object")
    aggregate = run.get("aggregate")
    if not isinstance(aggregate, dict):
        raise ValueError(f"{path}: missing aggregate metrics")
    tokens = int(aggregate.get("completion_tokens", 0))
    seconds = float(aggregate.get("api_wall_seconds", 0.0))
    if tokens <= 0 or seconds <= 0.0:
        raise ValueError(f"{path}: aggregate tokens and wall seconds must be positive")
    rows = run.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path}: missing holdout rows")
    return run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True, help="name for the consolidated record")
    parser.add_argument("--model", help="normalized model/source label (overrides per-run API model ID)")
    parser.add_argument(
        "--compare-revisions",
        action="store_true",
        help="keep different source revisions as separate candidates instead of rejecting them",
    )
    parser.add_argument("--note", action="append", default=[], help="append a measurement note")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("runs", nargs="+", type=Path, help="raw qwen38_iq3s_holdout.py JSON files")
    args = parser.parse_args()

    records = [(path, load_run(path)) for path in args.runs]
    first = records[0][1]
    for path, run in records[1:]:
        for key in ("runtime",):
            if run.get(key) != first.get(key):
                raise ValueError(f"{path}: {key} differs from {records[0][0]}")
        if not args.compare_revisions and run.get("revision") != first.get("revision"):
            raise ValueError(f"{path}: revision differs; pass --compare-revisions to compare builds")
        if args.model is None and run.get("model") != first.get("model"):
            raise ValueError(f"{path}: model differs; pass --model with a shared model/source label")
        for key in WORKLOAD_KEYS:
            if run["settings"].get(key) != first["settings"].get(key):
                raise ValueError(f"{path}: workload setting {key!r} differs from {records[0][0]}")

    grouped: dict[tuple[str, str], list[tuple[Path, dict[str, Any]]]] = defaultdict(list)
    for path, run in records:
        settings_key = json.dumps(run["settings"], sort_keys=True, separators=(",", ":"))
        revision_key = str(run.get("revision", "unknown")) if args.compare_revisions else ""
        grouped[(revision_key, settings_key)].append((path, run))

    candidates = []
    for (revision_key, settings_key), group in sorted(grouped.items()):
        settings = json.loads(settings_key)
        total_tokens = sum(int(run["aggregate"]["completion_tokens"]) for _, run in group)
        total_seconds = sum(float(run["aggregate"]["api_wall_seconds"]) for _, run in group)
        rates = [float(run["aggregate"]["api_wall_tokens_per_second"]) for _, run in group]
        cap = int(settings.get("max_tokens", 0))
        all_at_cap = all(
            all(int(row.get("completion_tokens", 0)) == cap for row in run["rows"])
            for _, run in group
        )
        candidates.append(
            {
                "revision": revision_key if args.compare_revisions else group[0][1].get("revision"),
                "settings": settings,
                "repeats": len(group),
                "completion_tokens": total_tokens,
                "api_wall_seconds": total_seconds,
                "pooled_api_wall_tokens_per_second": total_tokens / total_seconds,
                "per_run_api_wall_tokens_per_second": rates,
                "run_to_run_range_percent_of_mean": (
                    (max(rates) - min(rates)) / (sum(rates) / len(rates)) * 100.0
                ),
                "all_rows_reached_generation_cap": all_at_cap,
                "evidence": [
                    {"file": path.name, "sha256": sha256_file(path)} for path, _ in group
                ],
            }
        )

    fastest_rate = max(candidate["pooled_api_wall_tokens_per_second"] for candidate in candidates)
    for candidate in candidates:
        candidate["percent_slower_than_fastest"] = (
            fastest_rate - candidate["pooled_api_wall_tokens_per_second"]
        ) / fastest_rate * 100.0
    candidates.sort(key=lambda candidate: candidate["pooled_api_wall_tokens_per_second"], reverse=True)

    result = {
        "label": args.label,
        "hardware": "workstation-01 / single RTX 4090",
        "runtime": first.get("runtime"),
        "revision": first.get("revision") if not args.compare_revisions else None,
        "revisions": sorted({str(run.get("revision", "unknown")) for _, run in records}),
        "model": args.model if args.model is not None else first.get("model", "unknown"),
        "workload": {key: first["settings"].get(key) for key in WORKLOAD_KEYS},
        "candidates": candidates,
        "pooling": "sum completion tokens divided by sum API wall seconds",
        "notes": [
            "All inputs must share runtime and workload settings; complete settings define candidate groups.",
            "Source revision is part of the candidate key when --compare-revisions is enabled.",
            "Per-run raw JSON is retained in the workstation lab and identified here by filename and SHA-256.",
            *args.note,
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as target:
        json.dump(result, target, indent=2, ensure_ascii=False)
        target.write("\n")
    print(json.dumps({"candidates": candidates}, indent=2, ensure_ascii=False))
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
