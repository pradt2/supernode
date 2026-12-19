# Supernode

Build one fast, efficient inference runtime by adapting proven techniques from existing engines. Version 1 uses a shared config, CLI, and HTTP API with model-specific serving backends.

## Hardware and workflow

Use `workstation-01` over SSH for builds and tests. It has one RTX 4090; `/opt/inference-lab` is for experiments and `/opt/inference-prod` holds known-working personal configs. Work in this repository on this machine; validate on the workstation.
