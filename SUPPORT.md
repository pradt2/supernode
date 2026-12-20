# Support and compatibility tracker

**Updated:** 2026-12-21 · **Evidence baseline:** `397e3e1`

A model/quant combination is compatible only after Supernode loads and serves it out of the box, then matches or beats the fastest known framework on `workstation-01` with the same model, quant, and workload. Results up to 5% slower count as `pass*`; investigate the gap later if budget permits. More than 5% slower does not pass. Source presence or compilation alone does not pass this gate.

## Model status

| Model | Supernode implementation | Runtime evidence | Compatibility |
|---|---|---|---|
| Qwen4 | Native backend in `src/models/qwen4` | Q4_K_XL, two Hamlet runs: 253.3 weighted wall tok/s vs Seppia v0.6.4 at 245.1 and Strata v0.1.77 at 219.5. Q4 PPL 6.936 vs 6.918 (+0.26%) on 512 scored tokens. Q2_K_XL Hamlet runtime: 271.5 vs Seppia v0.6.4 at 244.7; PPL 6.775 vs 6.740 (+0.52%) | Q4 speed passed and PPL pass*; Q2 is 11.0% faster and PPL pass*. Both PPL checks are smoke-sized; repeat on broader data if budget permits |
| Muse Glimmer 1.5 | Native dense backend, CUDA attention kernels, and DFlash2 GGUF drafter in `src/models/muse_glimmer` and `src/models/common` | Q4_K loads and generates; full 15-token DFlash block runs, but did not improve sampled decode in the first controlled comparison | Not passed |
| Inkling 2 Mini | Seppia-derived backend and Unsloth GGUF/DSpark loader in `src/models/inkling2` | Q4_K_XL PPL is 2.8124 vs NInfer 2.8105; automatic no-draft Hamlet runs measured 188.0 and 187.9 wall tok/s vs NInfer's best 185.4. Matched k8v4 comparison: Supernode no-draft 187.9 vs NInfer no-draft 144.8 | Q4_K_XL passed; other quant families pending. Explicit DSpark remains slower than no-draft |
| Qwen 3.8 Flash Next | Qwen4Exp backend runs the 2560×640, 512-expert top-10 model with mixed IQ3_S/IQ2_S/Q2_0 experts; dense Q2_0 and Q3_K GGUF paths are implemented. Q2_0 up/down now dispatch through a Qwen38 compile-time shape specialization; file-backed expert streaming remains missing | ISTA Q2_0 PPL smoke is 7.43 after the expert pair-ordering fix. Two fresh-process warm-holdout pairs show the specialization at 85.2 API / 98.6 decode tok/s pooled vs the previous generic shape at 76.7 / 90.4 (+11.0% API, +9.1% decode). Strata Control 0.2.28 / engine 0.1.73 with suffix spec=4 measures 111.7 / 127.4, leaving Supernode 23.7% / 22.6% slower. [Warm holdout comparison](benchmark/results/qwen38-q2-istadas-warmholdout-specialization-4090-20261221.json), [cache target sweep](benchmark/results/qwen38-q2-istadas-cache-target-sweep-4090-20261221.json), [PPL before/after](benchmark/results/qwen38-q2-istadas-supernode-ppl-before-after-expert-fix-20261220.json), [IQ3_S run](benchmark/results/qwen38-iq3s-supernode-d593a93-4090-hamlet-20261220.json), [Q4 reference](benchmark/results/qwen38-q4kxl-adamant-4090-hamlet-20261220.json) | Q2 quality recovered; speed not passed |

## Quant inventory

| Model | Public Unsloth quants | Public UkisAI Swift quants | Public ISTA-DAS quants | In lab / next |
|---|---|---|---|---|
| Qwen4 | UD-Q2_K_XL, Q3_K_XL, Q4_K_XL, Q5_K_XL, Q6_K_XL | Q2_K_XL, Q3_K_XL, Q4_K_XL, Q5_K_XL, Q6_K_XL | Q2_K_XL, Q3_K_XXS/K/K_XL, Q4_K_S; IQ2_S/IQ3_XXS/IQ3_S | Unsloth Q2_K_XL and Q4_K_XL measured; speed gates pass and both 512-token PPL checks are pass*. Acquire and qualify Swift/ISTA candidates |
| Muse Glimmer 1.5 | UD-Q2_K_XL, Q3_K_XL, Q4_K_XL, Q5_K_L/M/XL, Q6_K_XL | No public Swift GGUF found | No ISTA-DAS GGUF found | Unsloth Q4 and DFlash2 are present. Qualify best Q2–Q6 candidates and check for new Swift releases |
| Inkling 2 Mini | UD-Q2_K_XL, Q3_K_XL, Q4_K_M/XL | Q2, Q3, Q4, Q5_K_S/M, Q6_K_S/K/L variants | Q2_K_XL; IQ2_S/IQ3_XXS/IQ3_S | Unsloth Q4_K_XL passed; DSpark parity pending. Other local source quants need inventory |
| Qwen 3.8 Flash Next | UD-Q2_0, Q2_K_XL, Q3_K_XL, Q4_K_XL, Q5_K_XL, Q6_K_XL | Q2_K, Q2_K_L, Q3, Q4, Q5, Q6 variants | Q2_0, IQ2_XS, IQ3_XXS, IQ3_S | ISTA Q2_0 quality recovered and top-k 10 specialization is measured, but speed remains outside pass*; continue optimizing, then qualify remaining variants |

Quant availability checked against the public Hugging Face model repositories on 2026-12-20. The table names representative Q2–Q6 releases rather than every same-bit variant. Compatibility still requires load, quality and same-target performance evidence for each selected combination.

## Framework candidates

At most five candidates are tracked per model. The lab already has some older result files; settings and revisions need reproduction before they serve as compatibility evidence.

| Model | Candidate frameworks researched | Candidate results on RTX 4090 | Current reference |
|---|---|---|---|
| Qwen4 | [Seppia](https://github.com/sfumato-ai/seppia), [NInfer All RTX 4090](https://github.com/spk-c/ninfer-all-rtx4090), [Strata](https://github.com/Niko1221/Strata), llama.cpp with Unsloth GGUF | Q4: Seppia v0.6.3 rerun 469.0 tok/s; Q2: Seppia v0.6.4 244.7 weighted wall tok/s vs Supernode 271.5 | Seppia remains the Q4 reference; Supernode is faster in the single Q2 comparison |
| Muse Glimmer 1.5 | [Glimmer Turbo](https://github.com/NevermindNilas/glimmer-turbo), stock llama.cpp, [official Meta Muse inference](https://github.com/meta-models/muse-inference), vLLM | Turbo, stock, Meta, and Supernode measured; Supernode remains slower | Glimmer Turbo: 222 tok/s vs stock 121 tok/s |
| Inkling 2 Mini | [Strata](https://github.com/Niko1221/Strata), [RustingStrata](https://github.com/RustingStudio/RustingStrata), llama.cpp mainline and Unsloth build, [NInfer-all](https://github.com/iamwavecut/ninfer-all) | Strata 0.1.83: 114.8 weighted decode tok/s; llama.cpp `7b923e60a`: 103.2 without drafting, 116.7 with DSpark; RustingStrata 1.8.6: 108.1 plain, 109.2 with n-gram draft; Unsloth b12588: 30.7; NInfer-all `06df21e774fd`: 185.4 wall tok/s with DSpark7. Current matched k8v4 runs: NInfer 144.8 plain / 156.2 DSpark; Supernode 187.9 plain / 138.6 DSpark | Supernode Q4_K_XL no-draft is faster on the matched-cache suite and narrowly above NInfer's best recorded run; other quants pending |
| Qwen 3.8 Flash Next | [Strata](https://github.com/Niko1221/Strata), [Adamant](https://github.com/nixcat-dev/adamant), [Lean-QwenFlash](https://github.com/MaxDevv/lean-qwenflash), NInfer All RTX 4090, llama.cpp | Q4_K_XL: Adamant 70.2 tok/s. IQ3_S: Adamant 206.5, Strata 148.8, NInfer `2026-12-20.1+06df21e` 103.2, Supernode 44.5. Latest matched warm Q2_0 holdout: Strata 111.7 API / 127.4 decode; specialized Supernode 85.2 / 98.6 with a 15.75 GiB expert cache | Q2_0 quality is recovered; specialized holdout remains 23.7% below Strata at the API boundary, outside pass*. IQ3_S ranking also needs matched thinking settings |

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
| Supernode | `e8260da` | Same target and DFlash2 files | Same workload and settings; two reruns | 457.7, 467.1 tok/s; mean 462.4 |

The two current-revision reruns varied by 9.4 tok/s and averaged 1.4% below the direct Seppia rerun, so Qwen4 Q4 meets the speed gate as pass*. Detailed metrics are in [`benchmark/results/qwen4-q4kxl-4090-short-code.json`](benchmark/results/qwen4-q4kxl-4090-short-code.json), [`benchmark/results/qwen4-q4kxl-e8260da-short-code-4090.json`](benchmark/results/qwen4-q4kxl-e8260da-short-code-4090.json), and [`benchmark/results/qwen4-q4kxl-e8260da-rerun2-short-code-4090.json`](benchmark/results/qwen4-q4kxl-e8260da-rerun2-short-code-4090.json).

## Qwen4 Unsloth Q2_K_XL comparison

| Runtime | Target / settings | 1 paragraph | 3 paragraphs | 12 paragraphs | Weighted wall tok/s | Structure |
|---|---|---:|---:|---:|---:|---|
| Supernode `70ba3a0` | Unsloth UD-Q2_K_XL, shared Q8 MTP draft 1; RTX 4090, 262144 context, T=0.6, top-p 0.95, top-k 40, seed 42, reasoning off | 158.4 | 286.4 | 287.2 | 271.5 | Passed |
| Seppia `v0.6.4` | Same target, shared Q8 MTP draft 1 and sampling/context settings | 132.8 | 258.7 | 263.8 | 244.7 | Passed |

Both runs used the same three Hamlet prompts and passed the requested paragraph/sentence checks. Their generated token counts differ (1938 vs 1812), despite the shared seed, so treat this as a runtime speed result rather than output parity. Supernode was 11.0% faster by aggregate generated tokens divided by wall time. A same-file, same-token-ID 512-token PPL smoke measured 6.77499 for Supernode and 6.74015 for Seppia, a 0.517% increase: quality is pass* on this small corpus, with a broader repeat deferred if future budget permits. [PPL record](benchmark/results/qwen4-q2xl-ppl-parity-4090-20261220.json). Runtime records: [Supernode](benchmark/results/qwen4-q2xl-supernode-70ba3a0-mtp1-4090-hamlet-20261220.json), [Seppia](benchmark/results/qwen4-q2xl-seppia-v064-mtp1-4090-hamlet-20261220.json).

## Qwen4 Unsloth Q4_K_XL framework comparison

Two current Supernode runs averaged 253.3 weighted API wall tok/s. Seppia v0.6.4 averaged 245.1 with the same model file, context, FP8 KV, DFlash2 width 7, sampling and prompts; Strata v0.1.77 averaged 219.5 with its strongest tested Q4 profile (MTP width 6, 262144 context, INT8 KV, 32768 resident KV cells). Supernode was 3.3% faster than Seppia and 15.4% faster than Strata on this small three-turn workload. It answered the 12-paragraph request with 12 paragraphs on both runs; Seppia and Strata each returned 13, so this is a normalized token-throughput comparison, not output parity. A same-file, same-token-ID PPL smoke measured 6.93585 for Supernode vs 6.91770 for Seppia v0.6.4 (+0.262%, pass*); mean teacher-forced scoring throughput was 47.3 vs 97.2 tok/s, a separate diagnostic gap from generation throughput. Broader PPL data is still needed. [Full comparison and PPL evidence](benchmark/results/qwen4-q4xl-framework-comparison-4090-20261220.json).

## Qwen 3.8 Flash Next IQ3_S comparison

| Runtime | Target / settings | 1 paragraph | 3 paragraphs | 12 paragraphs | Weighted wall tok/s | Structure |
|---|---|---:|---:|---:|---:|---|
| Adamant 0.2.1 | ISTA-DAS IQ3_S, 262144 context, INT8 KV, MTP6, suffix draft 3 | 133.6 | 190.6 | 221.5 | 206.5 | Passed |
| Strata 0.1.73 | Same target, K8V4, adaptive MTP4 | 104.7 | 157.2 | 152.6 | 148.8 | Passed |
| NInfer `2026-12-20.1+06df21e` | Same target, K8V4, adaptive MTP4; 40 GiB host expert cap | 69.3 | 85.0 | 113.6 | 103.2 | Passed |

The recorded runs used the same Hamlet prompts, temperature 0.6, top-p 0.95 and seed 42, but the thinking setting was not matched: Supernode disabled reasoning while the external candidates generated reasoning tokens. Their output lengths and rates therefore cannot be ranked. The draft and KV settings also differ. NInfer's uncapped host-weight startup hit the machine's memory ceiling, so its run used a 40 GiB pinned-expert cap. These remain structural checks only; rerun the comparison with thinking off everywhere and measure target quality separately. Detailed records: [Adamant](benchmark/results/qwen38-iq3s-adamant-4090-hamlet-20261220.json), [Strata](benchmark/results/qwen38-iq3s-strata-rerun-4090-hamlet-20261220.json), [NInfer](benchmark/results/qwen38-iq3s-ninfer-all-4090-hamlet-20261220.json).

Supernode now loads this ISTA-DAS GGUF and its shared Q8 MTP sidecar. With an 18 GiB VRAM budget and 36 GiB MoE host target, it measured 44.5 weighted wall tok/s and passed all three structure checks; its MTP accepted 1.0–1.4 tokens per round. No-draft measured 50.4 tok/s but returned 11 paragraphs on the 12-paragraph request. Adamant's 206.5 tok/s is the reference, so neither Supernode setting passes speed. Raising the VRAM budget to 20 GiB and lowering the MoE host target to 32 GiB enlarged the cache from 109 to 154 of 512 experts per layer but reduced throughput to 19.0 tok/s and also missed one paragraph. Results: [Supernode MTP](benchmark/results/qwen38-iq3s-supernode-d593a93-4090-hamlet-20261220.json), [no-draft](benchmark/results/qwen38-iq3s-supernode-d593a93-nodraft-4090-hamlet-20261220.json), [larger-cache trial](benchmark/results/qwen38-iq3s-supernode-d593a93-32gbhost-4090-hamlet-20261220.json). The GGUF uses mixed IQ3_S, IQ2_S, and Q2_0 blocks; codebook decoding for the added formats is embedded in Supernode.

## Qwen 3.8 Flash Next ISTA Q2_0 investigation

Q3_K and Q2_0 dense GGUF weights are supported by the loader and generic CUDA dense path. Real Qwen Q2_0 PLE table/key, Q3_K token embedding and Q5_K output-head tensor parity checks pass. The model still scored PPL 1156.41 and generated repeated 4s after those checks, which led to an isolated Qwen38-shaped MoE expert test (hidden 2560, intermediate 640, 512 experts, top-10). That test found `decode_row_chunk32` paired nonadjacent Q2 codes for tensor-core inputs. Commit `72fd268` corrected the pair ordering; targeted expert tests passed for M=1 and M=4. On the same 24-token corpus and token digest, PPL fell from 1156.41 to 7.43 with default dense=int8; dense=bf16 scored 7.58. A 4K no-draft Hamlet smoke now produces a coherent four-sentence answer with 0 prompt-cache hits.

Quality is recovered. A matched 3-prompt run (74-token prompts, 128-token cap, no API cache hits) gave Supernode 77.3 wall / 91.3 engine decode tok/s vs Strata 0.1.73 at 85.1 / 125.7. The 9.2% wall gap is outside the 5% pass* band. Supernode used a 15.75 GiB MoE cache holding 253/512 experts per layer and hit 89.3%; Strata's profiled adaptive cache reported 89.8–96.6% per run. A Qwen38-shaped kernel microbenchmark measured Q2_0 up/down at 16.03/14.62 μs for M=1; coalescing Q2 byte reads changed latency by less than 0.2% and was reverted. Profile-guided expert residency and the generic Q2_0 decode kernel remain likely speed targets. Records: [matched runtime comparison](benchmark/results/qwen38-q2-istadas-supernode-cache-vs-strata-4090-short-20261220.json), [kernel benchmark](benchmark/results/qwen38-q2-istadas-expert-kernel-4090-20261220.json), [PPL before/after](benchmark/results/qwen38-q2-istadas-supernode-ppl-before-after-expert-fix-20261220.json), [real-tensor parity checks](tests/l0/kernels_dense_gemv.cpp), [expert regression test](tests/l0/kernels_moe_experts.cpp).

## Qwen 3.8 Flash Next Unsloth Q4_K_XL baseline

| Runtime | Target / settings | 1 paragraph | 3 paragraphs | 12 paragraphs | Weighted wall tok/s | Structure |
|---|---|---:|---:|---:|---:|---|
| Adamant 0.2.1 | Unsloth UD-Q4_K_XL; 262144 context, K8V4, MTP6, suffix draft 3; T=0.6, top-p 0.95, seed 42 | 41.7 | 66.7 | 75.7 | 70.2 | Passed |

The model was converted to Adamant's standalone pack format from the Unsloth Q4_K_XL GGUF and the available shared MTP weights. It loaded with 21.5 GiB on GPU, 47.2 GiB pinned in host RAM, and 8.2 GiB of experts served from SSD. This is the same target quant that Supernode currently fails to load; it is now the speed reference for that combination. The three-turn JSON record is [here](benchmark/results/qwen38-q4kxl-adamant-4090-hamlet-20261220.json). Structural validity does not establish semantic or quantization quality.

## Inkling 2 Mini Q4_K_XL investigation

| Runtime | Revision | Settings | 1 paragraph | 3 paragraphs | 12 paragraphs | Quality |
|---|---|---|---:|---:|---:|---|
| Strata | 0.1.83 / Inkling engine 0.1.83 | RTX 4090, context 262144, FP16 KV, DFlash 2, T=0.6, top-p 0.95, seed 42 | 110.6 | 113.2 | 116.0 | Coherent; exact requested paragraph and sentence counts |
| llama.cpp mainline | `7b923e60a` | RTX 4090, context 262144, Q8 KV, DSpark DFlash2, T=0.6, top-p 0.95, seed 42 | 127.6 | 115.9 | 115.2 | Coherent; exact requested paragraph and sentence counts |
| llama.cpp mainline | `7b923e60a` | Same settings, no drafter | 105.4 | 104.3 | 102.5 | Coherent; exact requested paragraph and sentence counts |
| RustingStrata | 1.8.6 | RTX 4090, context 262144, FP16 KV, no drafter, T=0.6, top-p 0.95, seed 42 | 108.4 | 108.7 | 107.8 | Coherent; exact requested paragraph and sentence counts |
| RustingStrata | 1.8.6 | Same settings, n-gram draft max 16 | 126.6 | 113.9 | 105.7 | Coherent; exact requested paragraph and sentence counts |
| Unsloth llama.cpp | `b12588-mix-c0c3de8` | RTX 4090, context 262144, Q8 KV, CPU/GPU auto fit | 30.8 | 30.6 | 30.7 | Coherent; exact requested paragraph and sentence counts; old GGUF layout |
| NInfer-all | `06df21e774fd` | Mainline UD-Q4_K_XL target converted to `.ninfer`, rk4v4 KV, DSpark7, context 262144 | 167.9 decode | 198.8 decode | 186.9 decode | Coherent; exact requested paragraph and sentence counts |
| Supernode, automatic | `833e2da` | Same target; context 262144, k8v4 KV; automatic profile resolves to no drafter | 180.2 wall | 189.5 wall | 188.8 wall | All three exact paragraph/sentence checks pass |
| Supernode, DSpark | `9e32087` | Same target and k8v4 KV; DSpark7 using the Unsloth Q8_0 GGUF | 150.6 wall | 155.1 wall | 150.4 wall | All three checks pass; 0.11–0.14 accepted tokens/round |

Supernode's fixed-corpus PPL is 2.8124 (mean NLL 1.0341) against NInfer's 2.8105 (1.0334); both use the same 2,723 target tokens and token-ID digest `19094e4e612a12b1`. This closes the target quality mismatch. In the repeated three-turn Hamlet suite, Supernode automatic no-draft k8v4 measured 188.0 tok/s; a current explicit no-draft rerun measured 187.9. NInfer's fastest external run used rk4v4 plus DSpark7 at 185.4 tok/s, and a second run measured 177.9. With the cache fixed to k8v4, NInfer measured 144.8 without drafting and 156.2 with DSpark7, while Supernode measured 187.9 without drafting and 138.6 with DSpark7. All these runs passed the requested paragraph and sentence checks. The DSpark port's low acceptance still makes it slower than plain Supernode; automatic Inkling startup leaves the drafter off. Results: [NInfer rk4v4 DSpark7](benchmark/results/inkling2-q4kxl-ninfer-all-4090-hamlet-20261220.json), [NInfer rk4v4 rerun](benchmark/results/inkling2-q4kxl-ninfer-all-rk4v4-dspark7-rerun-4090-hamlet-20261220.json), [NInfer k8v4 plain](benchmark/results/inkling2-q4kxl-ninfer-all-k8v4-nodraft-4090-hamlet-20261220.json), [NInfer k8v4 DSpark7](benchmark/results/inkling2-q4kxl-ninfer-all-k8v4-dspark7-4090-hamlet-20261220.json), [Supernode current k8v4 plain](benchmark/results/inkling2-q4kxl-supernode-f077724-k8v4-nodraft-4090-hamlet-20261220.json), [Supernode current k8v4 DSpark7](benchmark/results/inkling2-q4kxl-supernode-f077724-k8v4-dspark7-4090-hamlet-20261220.json), [Supernode earlier automatic](benchmark/results/inkling2-q4kxl-supernode-833e2da-auto-k8v4-4090-hamlet-20261220.json), [Supernode PPL](benchmark/results/inkling2-q4kxl-supernode-fee346a-ppl-20261220.json), and [earlier DSpark cache results](benchmark/results/inkling2-q4kxl-supernode-9e32087-dspark-k8v4-4090-hamlet-20261220.json).

DSpark target IDs `[5, 23, 41]` refer to the residual entering those visits. Prompt prefill captured that state, while decode had captured the following visit's output. Commits `6477577` and `7956358` align both paths and retain FP32 taps through context mixing. The latest three-turn run passed structure checks but remains slower than no-draft; see [latest DSpark run](benchmark/results/inkling2-q4kxl-supernode-7956358-dspark-inputtap-f32-k8v4-4090-hamlet-20261220.json) and [prior BF16 context run](benchmark/results/inkling2-q4kxl-supernode-785c0b8-repeat-k8v4-4090-hamlet-20261220.json).

Commit `50050c8` tested 16-bit DSpark context caches against FP8. Acceptance stayed at 0.06–0.09 tokens/round and speed at 135.7/139.0/137.6 wall tok/s, so this cache change did not close the gap; see [the trial](benchmark/results/inkling2-q4kxl-supernode-50050c8-dspark-bf16ctx-k8v4-4090-hamlet-20261220.json).

## Build and test evidence

| Check | Result | Evidence |
|---|---|---|
| Base Seppia-derived CUDA `sm89` build | Passed | Commit `e5289c4`; full build completed on workstation |
| Base CPU suite | 37/37 passed | Commit `e5289c4`; `ctest -L cpu` |
| GGUF Q5_1 expert block | Passed | Commit `58f99f5`; Q5_1 storage sizing/decode CPU check and `test_models_qwen4` on workstation |
| GGUF IQ3_XXS and IQ3_S expert blocks | Passed | Commits `93b4169` and `70ba3a0`; Qwen4 Q2_K_XL load and three-turn Hamlet run on workstation |
| GGUF Q2_0 and IQ2_S expert blocks | Passed | Commits `16a5268` and `d593a93`; CPU sizing/policy checks, `sm89` build, and Qwen 3.8 IQ3_S model load and three-turn run on workstation |
| Dense GGUF Q2_0 and Q3_K blocks | Loader, synthetic kernels and real-tensor parity passed | Commits `b041d11`–`c0ba663`; Qwen PLE key/table, Q3_K embedding rows and Q5_K output-head rows pass on workstation |
| Qwen38-shaped Q2_0 MoE expert path | Targeted regression passed | Commits `3ff6daf`–`a23d268`; M=1 and M=4 Q2_0 expert up/down comparisons pass after `72fd268` fixed adjacent pair ordering |
| Qwen38 Q2_0 static-shape specialization | Targeted regression and build passed; repeated end-to-end gain | Commit `397e3e1`; M=1/M=4 expert up/down checks passed. Two fresh-process holdout pairs pooled at 85.2 API / 98.6 decode tok/s vs 76.7 / 90.4 before specialization (+11.0% / +9.1%); still outside the 5% gate vs Strata. [comparison](benchmark/results/qwen38-q2-istadas-warmholdout-specialization-4090-20261221.json), [kernel timings](benchmark/results/qwen38-q2-istadas-kernel-shape-specialization-4090-20261221.json) |
| Qwen38 Q2_0 cache target sweep | No improvement at 15gb; 17gb exploratory run regressed | 15gb target pooled at 84.2 API / 98.5 decode tok/s, effectively matching the 16gb reference. 17gb target reduced cache to 236/512 slots and 14.63 GiB; its single holdout was anomalously slow and needs profiling before attributing cause. [record](benchmark/results/qwen38-q2-istadas-cache-target-sweep-4090-20261221.json) |
| Qwen38 Q2_0 MTP width sweep | Width 1 retained | One holdout each: width 2 measured 78.4 API / 89.5 decode tok/s; width 4 measured 74.6 / 84.1. Both accepted more draft tokens than width 1 but were slower. [record](benchmark/results/qwen38-q2-istadas-mtp-width-sweep-4090-20261221.json) |
| Qwen38 Q2_0 expert kernel throughput | Measured; simple load coalescing not useful | `SEPPIA_MOE_BENCH=1` measures the model shape; grouping Q2 bytes changed M=1 up/down from 16.03/14.62 μs to 16.02/14.61 μs, so the trial was reverted. [record](benchmark/results/qwen38-q2-istadas-expert-kernel-4090-20261220.json) |
| Qwen38 Q2_0 route profiling and ranked cache seed | Built and exercised on RTX 4090 | `SEPPIA_MOE_ROUTE_TRACE` exports per-layer counts; `--moe-profile PATH` seeds each layer's available slots by those counts. Cache seeding ran through a three-prompt holdout; [evidence](benchmark/results/qwen38-q2-istadas-cache-profile-holdout-4090-20261220.json) |
| MoE cache CUDA regression | Passed | `build/sm89/test_kernels_moe_cache` passed on workstation-01 after the cache profile changes |
| Qwen38 `--moe-profile` serve option | Passed | Loaded the trace-derived CSV, started Q2_0 and generated 32 tokens; [smoke record](benchmark/results/qwen38-q2-istadas-cli-profile-smoke-20261220.json) |
| Muse GGUF family/config registry | Passed | Commit `4228323`; built and ran `test_models_registry` from a GitHub clone on workstation |
| Native Muse CUDA build | Passed | Commit `a78d7d3`; clean clone at `/opt/inference-lab/supernode`, `sm89` Release build |
| Muse Q4_K model load and generation smoke | Passed | 262144 context; short arithmetic prompt returned `4`; model uses its embedded chat template |
| Muse plain decode baseline | Captured | First 8 prompts × 3 seeds, 262144 context; 43.7 tok/s weighted, BF16 KV, no drafter |
| Muse DFlash2 full-block smoke and sampling benchmark | Ran; no speedup | Greedy output matched plain decode on the short smoke; first 8 prompts × 3 seeds, 42.3 tok/s weighted, 1.63 accepted drafts/round |
| Official Muse inference comparison | Complete | `0.1.0rc7`, official `cuda-int4-text` artifact, 262144 context, fixed Q4 KV; DFlash 130.0 tok/s, no DFlash 65.9 tok/s |
| Supernode Qwen4 UD-Q4_K_XL speed and quality | Speed passed; quality pass* | Two Hamlet runs averaged 253.3 weighted wall tok/s vs Seppia v0.6.4 at 245.1 and Strata v0.1.77 at 219.5. Same-quant PPL: 6.936 vs 6.918 (+0.26%) on 512 same-token-ID scored tokens; PPL scoring averaged 47.3 vs 97.2 tok/s. [record](benchmark/results/qwen4-q4xl-framework-comparison-4090-20261220.json) |
| Supernode Qwen4 UD-Q2_K_XL runtime and quality | Pass* | Runtime: 271.5 weighted wall tok/s vs Seppia v0.6.4's 244.7 on the same Hamlet prompts and shared MTP draft 1. PPL: 6.775 vs 6.740 (+0.52%) on 512 same-token-ID scored tokens; broader quality repeat is deferred. [PPL record](benchmark/results/qwen4-q2xl-ppl-parity-4090-20261220.json) |
| Supernode Qwen 3.8 ISTA-DAS IQ3_S load smoke | Passed | Loaded the mixed-format model and scored 24 tokens at 22.5 tok/s; this tiny corpus is only a load smoke, not quality evidence; [record](benchmark/results/qwen38-iq3s-supernode-ppl-20261220.json) |
| Supernode Qwen 3.8 ISTA-DAS Q2_0 smoke | Quality passed; speed not passed | Same 24-token corpus PPL is 7.43 after expert fix; matched 3-prompt uncached comparison is 77.3 wall / 91.3 engine decode tok/s vs Strata 85.1 / 125.7. [comparison](benchmark/results/qwen38-q2-istadas-supernode-cache-vs-strata-4090-short-20261220.json) |
| Supernode Qwen 3.8 Q2_0 static-shape warm holdout | Repeated internal gain; compatibility not passed | Two fresh processes at each source, same unrelated 96-token warmup, then three 96-token holdouts. Pooled static specialization is 85.2 API / 98.6 decode tok/s vs generic shape 76.7 / 90.4; +11.0% / +9.1%. This measures throughput only. [comparison](benchmark/results/qwen38-q2-istadas-warmholdout-specialization-4090-20261221.json) |
| Strata Qwen 3.8 Q2_0 warm profile holdout | Current framework reference; compatibility not passed | Same warmup and 96-token holdouts: 111.7 API / 127.4 engine decode tok/s with fp16 KV and suffix spec=4 (3/13 proposed tokens accepted). Specialized Supernode is 23.7% slower by API rate and 22.6% slower by decode rate. [record](benchmark/results/qwen38-q2-strata-warmholdout-4090-20261221.json), [comparison](benchmark/results/qwen38-q2-istadas-warmholdout-specialization-4090-20261221.json) |
| Supernode Qwen 3.8 Q2_0 route-profile cache seed | Internal gain; compatibility not passed | Three-prompt holdout median: 92.4 vs 81.9 decode tok/s for default seed (+12.8%). Same holdout on Strata measured 126.3 decode / 112.0 API wall tok/s; profile-seeded Supernode was 26.8% slower in decode, outside pass*. [trace](benchmark/results/qwen38-q2-istadas-moe-route-trace-hamlet-4090-20261220.csv), [holdout comparison](benchmark/results/qwen38-q2-istadas-cache-profile-holdout-4090-20261220.json) |
| Strata Qwen 3.8 ISTA-DAS Q2_0 short comparison | Measured; quality passed | Matched three 74-token prompts and sampling, 128-token cap: 85.1 weighted API wall / 125.7 engine decode tok/s; profiled cache hit rate 89.8–96.6% |
| Strata Qwen 3.8 IQ3_S rerun | Measured; structure passed | 148.8 weighted wall tok/s at 262144 context with MTP4 adaptive speculation; [result](benchmark/results/qwen38-iq3s-strata-rerun-4090-hamlet-20261220.json) |
| Unsloth Qwen 3.8 Q4_K_XL load | Blocked before inference | Q5_1 GGUF types parse and the model begins loading. The existing per-layer GPU residency plan fails: at 18 GiB VRAM it needs 56.3 GiB pinned host RAM, above the 45.8 GiB available; a smaller offload target leaves too many full layers on GPU and hits CUDA OOM |
| NInfer Qwen 3.8 IQ3_S rerun | Measured; structure passed | 103.2 weighted wall tok/s with adaptive MTP4 and a 40 GiB host expert cap; [result](benchmark/results/qwen38-iq3s-ninfer-all-4090-hamlet-20261220.json) |
| Adamant Qwen 3.8 IQ3_S rerun | Measured; structure passed | 206.5 weighted wall tok/s with its IQ3_S pack, MTP6, INT8 KV and suffix draft; [result](benchmark/results/qwen38-iq3s-adamant-4090-hamlet-20261220.json) |
| Supernode Qwen 3.8 ISTA-DAS IQ3_S run | Loaded; structure passed; speed unranked | 44.5 weighted wall tok/s with MTP6; prior framework comparison used different thinking settings; 20 GiB cache sizing trial measured 19.0 and failed the last structure check; [baseline](benchmark/results/qwen38-iq3s-supernode-d593a93-4090-hamlet-20261220.json), [cache trial](benchmark/results/qwen38-iq3s-supernode-d593a93-32gbhost-4090-hamlet-20261220.json) |
| Supernode Qwen 3.8 no-draft run | Measured; structure failed; speed unranked | 50.4 weighted wall tok/s; 11 instead of 12 paragraphs on the final request; [result](benchmark/results/qwen38-iq3s-supernode-d593a93-nodraft-4090-hamlet-20261220.json) |
| Adamant Qwen 3.8 Unsloth Q4_K_XL baseline | Measured; structure passed | 70.2 weighted wall tok/s with K8V4, MTP6, suffix draft 3, 21.5 GiB GPU / 47.2 GiB pinned RAM / 8.2 GiB SSD expert tier; [result](benchmark/results/qwen38-q4kxl-adamant-4090-hamlet-20261220.json) |
| Inkling 2 Mini Q4_K_XL GGUF load and prompt tokenization | Passed | Mainline Unsloth layout loads; 74 prompt token IDs match llama.cpp exactly |
| Inkling target PPL | Passed | 2.8124 vs NInfer 2.8105 on the same 2,723 tokens; [result](benchmark/results/inkling2-q4kxl-supernode-fee346a-ppl-20261220.json) |
| Supernode Inkling Q4_K_XL compatibility | Passed quality and speed | Automatic no-draft: 188.0 weighted wall tok/s; current explicit no-draft rerun: 187.9; fastest external NInfer run: 185.4 |
| Supernode Inkling DSpark7 | Measured; not selected automatically | Current k8v4 run: 138.6 weighted wall tok/s and 0.07–0.08 accepted tokens/round; NInfer k8v4 DSpark run: 156.2 |
| DSpark tap alignment | Corrected and built | Prompt and decode retain the FP32 state entering each configured target visit; `test_kernels_draft_block` passes. Latest Q4_K_XL run: 134.9/137.1/138.3 wall tok/s, 0.05–0.08 accepted tokens/round; [result](benchmark/results/inkling2-q4kxl-supernode-7956358-dspark-inputtap-f32-k8v4-4090-hamlet-20261220.json) |
| Strata Inkling Q4_K_XL rerun | Measured | RTX 4090, FP16 KV + DFlash2, coherent answers, 114.8 weighted decode tok/s |
| RustingStrata Inkling Q4_K_XL | Measured | RTX 4090, 108.1 tok/s plain and 109.2 with n-gram draft; both structurally valid |
| Unsloth llama.cpp Inkling Q4_K_XL | Measured | Old-layout target and Q8 KV; structurally valid at 30.7 tok/s with automatic CPU/GPU fit |
| Mainline llama.cpp Inkling candidate | Measured | CUDA `sm89`, exact Q4_K_XL; 103.2 decode tok/s plain and 116.7 with DSpark DFlash2; prose quality and requested structure passed |
| Inkling DSpark proposal parity | Pending | Trace proposal logits and recurrent state against NInfer; current draft path regresses throughput |
| Model quality and compatibility checks | Pending | Required per model/quant |
| Supernode comparison against fastest candidate | Pending | Required per model/quant |

## Next gates

1. Compare Inkling DSpark proposal logits and recurrent state with NInfer; keep automatic drafting off unless a fix beats Supernode's no-draft baseline.
2. Reduce the Qwen 3.8 Q2_0 speed gap. The Qwen38 top-k 10 specialization passed M=1/M=4 checks and repeated holdouts confirm an 11.0% API / 9.1% decode gain, but it remains over 20% behind Strata. MTP widths 2 and 4 accepted more draft tokens but were slower than width 1. A 15gb host target showed no pooled gain; a 17gb run shrank the resident set and was anomalously slow. Profile cache misses, per-layer residency, and Q2 expert kernels before more cache tuning; then test a higher-impact decode schedule and rerun. Rank IQ3_S under matched thinking settings and repeat its same-quant comparisons.
3. Repeat Qwen4 Q2 and Q4 quality on broader data if budget permits; investigate Q4 teacher-forced scoring throughput. Then inventory remaining Q2–Q6 files per source/model and run load, quality, and comparative checks before marking compatibility.
