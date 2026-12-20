# Support and compatibility tracker

**Updated:** 2026-12-20 · **Evidence baseline:** `1ba36b8`

A model/quant combination is compatible only after Supernode loads and serves it out of the box, then matches or beats the fastest known framework on `workstation-01` with the same model, quant, and workload. Source presence or compilation alone does not pass this gate.

## Model status

| Model | Supernode implementation | Runtime evidence | Compatibility |
|---|---|---|---|
| Qwen4 | Native backend in `src/models/qwen4` | Q4_K_XL loaded with DFlash2; three exact-setting runs averaged 460.7 tok/s vs 469.0 for a same-day Seppia v0.6.3 rerun | Not passed: 1.8% below reference |
| Muse Glimmer 1.5 | Native dense backend, CUDA attention kernels, and DFlash2 GGUF drafter in `src/models/muse_glimmer` and `src/models/common` | Q4_K loads and generates; full 15-token DFlash block runs, but did not improve sampled decode in the first controlled comparison | Not passed |
| Inkling 2 Mini | Seppia-derived backend in `src/models/inkling2`; mainline Unsloth GGUF tensor map added | Q4_K_XL loads, but Supernode fails the quality gate. Its 74-token Hamlet prompt matches llama.cpp tokenization. Fastest screened candidate: NInfer-all at 187.3 weighted decode tok/s with DSpark; it used rk4v4 KV while other candidates used FP16/Q8 | Not passed |
| Qwen 3.8 Flash Next | No Supernode backend yet | Existing lab Seppia, Strata, and Adamant artifacts; candidate reproduction pending | Not passed |

## Quant inventory

| Model | Unsloth Q2–Q6 | Ukisai Swift Q2–Q6 | ISTA-DAS Q2–Q6 | Files identified in lab |
|---|---|---|---|---|
| Qwen4 | Pending | Pending | Pending | Unsloth UD-Q2_K_XL and UD-Q4_K_XL GGUF |
| Muse Glimmer 1.5 | Pending | Pending | Pending | INT4 Q4_K GGUF and DFlash2 drafter |
| Inkling 2 Mini | Pending | Pending | Pending | UD-Q4_K_XL GGUF and DFlash2 mix |
| Qwen 3.8 Flash Next | Pending | Pending | IQ3_S identified | ISTA-DAS GSQ-RCO IQ3_S, two shards |

## Framework candidates

At most five candidates are tracked per model. The lab already has some older result files; settings and revisions need reproduction before they serve as compatibility evidence.

| Model | Candidate frameworks researched | Candidate results on RTX 4090 | Current reference |
|---|---|---|---|
| Qwen4 | [Seppia](https://github.com/sfumato-ai/seppia), [NInfer All RTX 4090](https://github.com/spk-c/ninfer-all-rtx4090), [Strata](https://github.com/Niko1221/Strata), llama.cpp with Unsloth GGUF | Seppia v0.6.3 rerun: 469.0 tok/s; Supernode Q4_K_XL three-run mean: 460.7 tok/s on matching 80-prompt short+code suite | Seppia remains the current Q4_K_XL reference |
| Muse Glimmer 1.5 | [Glimmer Turbo](https://github.com/NevermindNilas/glimmer-turbo), stock llama.cpp, [official Meta Muse inference](https://github.com/meta-models/muse-inference), vLLM | Turbo, stock, Meta, and Supernode measured; Supernode remains slower | Glimmer Turbo: 222 tok/s vs stock 121 tok/s |
| Inkling 2 Mini | [Strata](https://github.com/Niko1221/Strata), [RustingStrata](https://github.com/RustingStudio/RustingStrata), llama.cpp mainline and Unsloth build, [NInfer-all](https://github.com/iamwavecut/ninfer-all) | Strata 0.1.83: 114.8 weighted decode tok/s; llama.cpp `7b923e60a`: 103.2 without drafting, 116.7 with DSpark; RustingStrata 1.8.6: 108.1 plain, 109.2 with n-gram draft; Unsloth b12588: 30.7; NInfer-all `06df21e774fd`: 187.3 with DSpark7. All produced structurally valid answers | NInfer-all is the fastest screened run; its rk4v4 KV setting differs from the FP16/Q8 settings above |
| Qwen 3.8 Flash Next | [Strata](https://github.com/Niko1221/Strata), [Adamant](https://github.com/nixcat-dev/adamant), [Lean-QwenFlash](https://github.com/MaxDevv/lean-qwenflash), NInfer All RTX 4090, llama.cpp | Historical lab files for Seppia, Strata, Adamant; controlled rerun pending | Strata is the first candidate to reproduce |

## Muse Glimmer comparison

| Runtime | Revision | Target / drafter | Settings | Mean decode |
|---|---|---|---|---:|
| Stock llama.cpp | 1.1.1-dev; exact revision not recorded | Same Q4_K target and DFlash2 drafter files as Turbo | RTX 4090, 262144 context, Q4_0 K/V, DFlash nmax 8, 9 fixed prompts × 3 seeds | 121 tok/s |
| Glimmer Turbo | `e922afc` | Same target and drafter files; Turbo uses its specialized DFlash tree path | Same context, KV quant, nmax, prompts, and seeds | 222 tok/s |
| Supernode | `a78d7d3` | Same Q4_K target; no drafter | 262144 context, BF16 KV, same 9 prompts × 3 seeds; weighted 16270 tokens / 374.927 decode seconds | 43.4 tok/s |
| Supernode | `29b895a` | Same Q4_K target; no drafter | 262144 context, BF16 KV, first 8 prompts × 3 seeds; weighted 15720 tokens / 359.992 decode seconds | 43.7 tok/s |
| Supernode | `29b895a` | Same Q4_K target and DFlash2 GGUF drafter; full 15-token block, adaptive drafting | 262144 context, BF16 KV, first 8 prompts × 3 seeds, temperature 1, top-p 0.95, top-k 64 | 42.3 tok/s; mean 1.63 accepted drafts per round |
| Official Meta inference | `0.1.0rc7` | Official `cuda-int4-text` target and bundled DFlash; fixed `q4_gs32_zpf16` KV | 262144 context, 9 fixed prompts × 3 seeds, max 700, temperature 1, top-p 0.95, top-k 64 | 130.0 tok/s with DFlash; 65.9 tok/s without DFlash |

Turbo was about 1.84× faster than stock on this workload. Tree stats showed 4.19 accepted tokens/step versus 3.02 for stock. Supernode's full-block DFlash run did not beat its plain decode baseline, so the current speculative path is not a performance pass. The official Meta artifact is a different target build/quant and uses fixed `q4_gs32_zpf16` KV; its speed is useful as a reference but is not an apples-to-apples compatibility result. A target GEMM threshold trial measured 42.25 tok/s and a batch-four attention trial regressed to 25.9–30.2 tok/s on sampled requests; both were reverted. Stock Q8 cache with nmax 15 hit a CUDA illegal memory access on the long-context prompt; the stable stock comparison uses Q4_0 cache and nmax 8.

## Qwen4 comparison

| Runtime | Revision | Target / drafter | Settings | Short+code decode |
|---|---|---|---|---:|
| Seppia | `v0.6.3` | Unsloth UD-Q4_K_XL; official Qwen4 DFlash2 | RTX 4090, 262144 context, FP8 KV, INT8 draft weights, 7 draft tokens, T=1, top-p 0.95, top-k 20, seed 42; 80-prompt suite | 469.0 tok/s (same-day rerun; historical run 473.6) |
| Supernode | `05726cb` | Same target and DFlash2 files | Same workload and settings; three runs | 460.3, 460.8, 461.0 tok/s; mean 460.7 |

Supernode was 1.8% below the direct Seppia rerun. Detailed metrics are in [`benchmark/results/qwen4-q4kxl-4090-short-code.json`](benchmark/results/qwen4-q4kxl-4090-short-code.json). This quant is loaded and serving, but has not passed the speed gate.

## Inkling 2 Mini Q4_K_XL investigation

| Runtime | Revision | Settings | 1 paragraph | 3 paragraphs | 12 paragraphs | Quality |
|---|---|---|---:|---:|---:|---|
| Strata | 0.1.83 / Inkling engine 0.1.83 | RTX 4090, context 262144, FP16 KV, DFlash 2, T=0.6, top-p 0.95, seed 42 | 110.6 | 113.2 | 116.0 | Coherent; exact requested paragraph and sentence counts |
| llama.cpp mainline | `7b923e60a` | RTX 4090, context 262144, Q8 KV, DSpark DFlash2, T=0.6, top-p 0.95, seed 42 | 127.6 | 115.9 | 115.2 | Coherent; exact requested paragraph and sentence counts |
| llama.cpp mainline | `7b923e60a` | Same settings, no drafter | 105.4 | 104.3 | 102.5 | Coherent; exact requested paragraph and sentence counts |
| RustingStrata | 1.8.6 | RTX 4090, context 262144, FP16 KV, no drafter, T=0.6, top-p 0.95, seed 42 | 108.4 | 108.7 | 107.8 | Coherent; exact requested paragraph and sentence counts |
| RustingStrata | 1.8.6 | Same settings, n-gram draft max 16 | 126.6 | 113.9 | 105.7 | Coherent; exact requested paragraph and sentence counts |
| Unsloth llama.cpp | `b12588-mix-c0c3de8` | RTX 4090, context 262144, Q8 KV, CPU/GPU auto fit | 30.8 | 30.6 | 30.7 | Coherent; exact requested paragraph and sentence counts; old GGUF layout |
| NInfer-all | `06df21e774fd` | Mainline UD-Q4_K_XL target converted to `.ninfer`, rk4v4 KV, DSpark7, context 262144 | 167.9 | 198.8 | 186.9 | Coherent; exact requested paragraph and sentence counts |
| Supernode | `89d0462` | Same model/workload; context 262144, FP8 KV, no drafter | 184–191 wall tok/s |  |  | Invalid: all turns hit token limits with empty answer text |
| Supernode | `1ba36b8` | Same workload, context 262144, FP8 KV, no drafter; final logit softcap 30 | 186.2 wall | 187.3 wall | 183.6 wall | Invalid: all turns hit token limits in reasoning and fail requested structure |

Strata's weighted rate was 114.8 decode tok/s (113.3 wall tok/s). Llama.cpp's DSpark run was 116.7 decode tok/s (113.0 wall tok/s); its no-draft run was 103.2 decode tok/s. RustingStrata plain and n-gram rates were 108.1 and 109.2 decode tok/s. The Unsloth build produced valid text but averaged 30.7 decode tok/s with automatic CPU/GPU fit. NInfer-all averaged 187.3 decode tok/s with DSpark7 and rk4v4 KV; that cache format differs from the FP16/Q8 candidate settings, so this is the current lead, not a fully matched cache comparison. Supernode's apparent rates are excluded because it did not produce usable text. Its rendered prompt is 74 tokens and matches llama.cpp token-for-token, including Inkling's thinking-channel prefill; tokenizer or prompt formatting is therefore not the cause of the current failure for this prompt. Results: [Strata](benchmark/results/inkling2-q4kxl-strata-4090-hamlet-20261220.json), [llama.cpp with DSpark](benchmark/results/inkling2-q4kxl-llama-mainline-dspark-4090-hamlet-20261220.json), [llama.cpp plain decode](benchmark/results/inkling2-q4kxl-llama-mainline-4090-hamlet-20261220.json), [RustingStrata plain](benchmark/results/inkling2-q4kxl-rustingstrata-4090-hamlet-20261220.json), [RustingStrata n-gram](benchmark/results/inkling2-q4kxl-rustingstrata-ngram-4090-hamlet-20261220.json), [Unsloth build](benchmark/results/inkling2-q4kxl-unsloth-b12588-4090-hamlet-20261220.json), [NInfer-all](benchmark/results/inkling2-q4kxl-ninfer-all-4090-hamlet-20261220.json), [prior invalid Supernode run](benchmark/results/inkling2-q4kxl-supernode-fp8-nodraft-invalid-20261220.json), and [softcap Supernode run](benchmark/results/inkling2-q4kxl-supernode-softcap-4090-hamlet-20261220.json).

For diagnosis, NInfer-all scored the same 2723-token corpus at perplexity 2.810 (mean NLL 1.033), while Supernode at `dc14aec` scored 304.493 (mean NLL 5.719). Both tokenize the corpus to the same FNV-1a token-ID digest `19094e4e612a12b1`. Multiplying direct GGUF expert multipliers by 64 worsened PPL to 2,191,804, so that normalization was reverted. Supernode now applies Inkling's cap-30 final logit softcap with BF16 rounding, matching NInfer's output rule, but PPL increased to 509.799 and generation remained invalid. This confirms that the cap is not the main correctness fix. Compare [NInfer PPL](benchmark/results/inkling2-q4kxl-ninfer-ppl-20261220.json), [uncapped-factor Supernode PPL](benchmark/results/inkling2-q4kxl-supernode-direct-factor-ppl-20261220.json), and [softcap Supernode PPL](benchmark/results/inkling2-q4kxl-supernode-softcap-ppl-20261220.json).

## Build and test evidence

| Check | Result | Evidence |
|---|---|---|
| Base Seppia-derived CUDA `sm89` build | Passed | Commit `e5289c4`; full build completed on workstation |
| Base CPU suite | 37/37 passed | Commit `e5289c4`; `ctest -L cpu` |
| Muse GGUF family/config registry | Passed | Commit `4228323`; built and ran `test_models_registry` from a GitHub clone on workstation |
| Native Muse CUDA build | Passed | Commit `a78d7d3`; clean clone at `/opt/inference-lab/supernode`, `sm89` Release build |
| Muse Q4_K model load and generation smoke | Passed | 262144 context; short arithmetic prompt returned `4`; model uses its embedded chat template |
| Muse plain decode baseline | Captured | First 8 prompts × 3 seeds, 262144 context; 43.7 tok/s weighted, BF16 KV, no drafter |
| Muse DFlash2 full-block smoke and sampling benchmark | Ran; no speedup | Greedy output matched plain decode on the short smoke; first 8 prompts × 3 seeds, 42.3 tok/s weighted, 1.63 accepted drafts/round |
| Official Muse inference comparison | Complete | `0.1.0rc7`, official `cuda-int4-text` artifact, 262144 context, fixed Q4 KV; DFlash 130.0 tok/s, no DFlash 65.9 tok/s |
| Supernode Qwen4 UD-Q4_K_XL benchmark | Loaded and measured; below reference | Three runs at 460.7 tok/s mean vs 469.0 tok/s for same-day Seppia v0.6.3; exact settings recorded above |
| Inkling 2 Mini Q4_K_XL GGUF load and prompt tokenization | Passed | Mainline Unsloth layout loads; 74 prompt token IDs match llama.cpp exactly |
| Inkling final-logit softcap | Compiled and measured; correctness still failing | Revision `1ba36b8`, cap 30 with BF16 rounding applied after prefill/decode heads; same-corpus PPL 509.799 vs 304.493 without the cap and 2.810 in NInfer |
| Supernode Inkling Hamlet generation | Failed quality gate | Three turns yielded empty parsed answer text and reached token limits; raw apparent speed excluded |
| Strata Inkling Q4_K_XL rerun | Measured | RTX 4090, FP16 KV + DFlash2, coherent answers, 114.8 weighted decode tok/s |
| RustingStrata Inkling Q4_K_XL | Measured | RTX 4090, 108.1 tok/s plain and 109.2 with n-gram draft; both structurally valid |
| Unsloth llama.cpp Inkling Q4_K_XL | Measured | Old-layout target and Q8 KV; structurally valid at 30.7 tok/s with automatic CPU/GPU fit |
| Mainline llama.cpp Inkling candidate | Measured | CUDA `sm89`, exact Q4_K_XL; 103.2 decode tok/s plain and 116.7 with DSpark DFlash2; prose quality and requested structure passed |
| Model quality and compatibility checks | Pending | Required per model/quant |
| Supernode comparison against fastest candidate | Pending | Required per model/quant |

## Next gates

1. Use teacher-forced layer or activation comparisons to isolate Inkling's large NLL gap; the final logit cap is implemented but does not restore quality.
2. Close the Qwen4 Q4_K_XL gap and reproduce the fastest Qwen 3.8 Flash Next and Muse Glimmer candidates with recorded revisions/settings.
3. Inventory Q2–Q6 files per source and model, then run load, quality, and comparative checks before marking compatibility.
