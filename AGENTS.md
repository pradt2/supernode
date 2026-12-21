# Supernode

Build one standalone, efficient inference runtime with shared config, CLI, and HTTP API. Model backends and model-specific runtime work, including scheduling, live in this project; builds and runs do not depend on external inference projects.

## Compatibility targets

Support Qwen4, Muse Glimmer 1.5, Inkling 2 Mini, and Qwen 3.8 Flash Next. Support Q2–Q6 quants from Unsloth, Ukisai Swift, and ISTA-DAS where available. A model/quant combination is compatible when it runs out of the box and matches or beats the fastest known framework for that combination.

## Research and validation

For each model, research likely frameworks and specialized branches, including Reddit discoveries. Benchmark up to five candidates on `workstation-01`, then port the best-performing useful techniques into Supernode. Keep the comparison tied to the same model, quant, and hardware.

Benchmark gate: a Supernode result matching or beating the fastest known framework passes. Up to 5% slower also passes with an asterisk (`pass*`); investigate that gap later if budget permits. More than 5% slower does not pass.

Work in this repository on this machine; use `workstation-01` over SSH for builds and tests. It has one RTX 4090; `/opt/inference-lab` is for experiments and `/opt/inference-prod` holds known-working personal configs. See `SUPPORT.md` for current compatibility and benchmark status.

## Priority and resources

Prioritise architectural and algorithmic improvements over adding quant support. Address the largest measured performance deficits first, favouring changes that help multiple models. Profile bottlenecks before optimising; avoid tuning without evidence. Keep CI green and resolve regressions before proceeding. Automate benchmark workflows and consolidate evidence instead of repeatedly committing raw results. Qualify more quants once their backend is competitive. Reassess priorities periodically using measured progress, remaining bottlenecks, and expected engineering return.

Supernode is the lab's top-priority project. Install development tools on either machine as needed. If resources conflict, reclaim disk space by removing existing model files when needed. Root access on `workstation-01` and local sudo access are authorized; do not store credentials in the repository.
