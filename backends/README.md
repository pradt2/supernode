# Model backends

Model implementations and optimized kernels belong in Supernode's source tree and use its shared runtime. Qwen4 is implemented in [`src/models/qwen4`](../src/models/qwen4). Other model backends should be ported into this project from selected techniques and code; builds and runs must not fetch or invoke another inference project.
