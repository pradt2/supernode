# Supernode

Build one fast, efficient inference runtime by adapting selected techniques and code from existing engines. Keep model-specific backends inside this project, using a shared config, CLI, and HTTP API. Builds and runs must not depend on fetching or invoking other inference projects.

## Hardware and workflow

Work in this repository on this machine; use `workstation-01` over SSH for builds and tests. It has one RTX 4090; `/opt/inference-lab` is for experiments and `/opt/inference-prod` holds known-working personal configs. Qwen4 is in `src/models/qwen4`.
