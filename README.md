# Supernode

Supernode is a personal inference runtime focused on speed and efficiency. Version 1 aims for a shared configuration system, CLI, and HTTP API, with model-specific serving backends where they perform best.

## Starting point

The initial codebase is adapted from Seppia v0.6.3 in `/opt/inference-lab/sources/seppia-v0.6.3` on `workstation-01`. It provides a native C++20/CUDA inference engine, including shared runtime components and existing model implementations. See [DESIGN.md](DESIGN.md) and [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) for its architecture.

Builds and tests run on `workstation-01`, which has a single RTX 4090. See [AGENTS.md](AGENTS.md) for the project workflow.
