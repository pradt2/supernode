# Support and compatibility tracker

**Updated:** 2026-12-20 · **Repository checkpoint:** `4228323`

A model/quant combination is **compatible** only after Supernode loads and serves it out of the box, then matches or beats the fastest known framework on `workstation-01` with the same model, quant, and workload. Source-code presence or a successful compile alone does not pass this gate.

## Model status

| Model | Supernode implementation | Out-of-box inference | Lab model files | Compatibility gate |
|---|---|---|---|---|
| Qwen4 | Seppia runtime copied into `src/models/qwen4` | Not verified in Supernode | Qwen4-35B-A3B Q4_K_M | Not passed |
| Muse Glimmer 1.5 | GGUF family/config probe only; no runtime factory or inference path | Not runnable yet | INT4 Q4_K target and DFlash2 drafter | Not passed |
| Inkling 2 Mini | Seppia runtime copied into `src/models/inkling2` | Not verified in Supernode | UD-Q4_K_XL and DFlash2 mix | Not passed |
| Qwen 3.8 Flash Next | No Supernode backend yet | Not runnable | ISTA-DAS GSQ-RCO IQ3_S GGUF shards | Not passed |

## Quant inventory

`Pending` means availability from that source has not yet been checked. `Unverified` means a file or format may exist, but Supernode has not run and benchmarked that model/quant combination.

| Model | Unsloth Q2–Q6 | Ukisai Swift Q2–Q6 | ISTA-DAS Q2–Q6 |
|---|---|---|---|
| Qwen4 | Pending | Pending | Pending |
| Muse Glimmer 1.5 | Pending | Pending | Pending |
| Inkling 2 Mini | Pending | Pending | Pending |
| Qwen 3.8 Flash Next | Pending | Pending | IQ3_S present in lab; runtime unverified |

## Framework research and comparison

| Model | Candidate frameworks researched (max 5) | Benchmarked on RTX 4090 | Current best reference | Supernode comparison |
|---|---:|---:|---|---|
| Qwen4 | 0 | 0 | Not established for this project | Not run |
| Muse Glimmer 1.5 | 0 | 0 | Not established for this project | Not run |
| Inkling 2 Mini | 0 | 0 | Not established for this project | Not run |
| Qwen 3.8 Flash Next | 0 | 0 | Not established for this project | Not run |

## Build and test evidence

| Check | Result | Evidence |
|---|---|---|
| Base Seppia-derived CUDA `sm89` build | Passed on workstation | Commit `e5289c4`; full build completed |
| Base CPU suite | 37/37 passed on workstation | Commit `e5289c4`; `ctest -L cpu` |
| Muse GGUF family/config registry test | Passed on workstation | Commit `4228323`; cloned GitHub checkout, `test_models_registry` |
| Model load, generation, and quality checks | Not run | Required for each supported model/quant |
| Comparative speed/efficiency benchmark | Not run | Required against the best discovered framework |

## Next gates

1. Inventory available Q2–Q6 files per model and source; choose up to five plausible frameworks per model.
2. Benchmark those candidates on the RTX 4090 and record exact revisions, files, settings, quality checks, and throughput.
3. Implement each winner inside Supernode; do not make builds or runs fetch or invoke another inference project.
4. Re-run load, generation, quality, and comparative performance checks before marking a model/quant combination compatible.
