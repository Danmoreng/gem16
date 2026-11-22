# Inkling 2 Mini Support in GEM 16

## Detailed implementation plan and review of llama.cpp PRs #32694 and #32695

**Prepared:** 20 November 2026

**Target repository:** [Danmoreng/gem16](https://github.com/Danmoreng/gem16)

**Target model:** `thinkingmachines/Inkling-2-Mini`

**Primary deployment goal:** useful local coding inference on one NVIDIA GPU with approximately 16 GiB of VRAM, initially batch size 1.

**Document status:** engineering plan with a calibrated K3 text checkpoint and an experimental native SM120 runner. The 22 November section records the implementation and measurements completed after the initial review.

This document consolidates the model configuration and checkpoint metadata, the Hugging Face launch article, the relevant SGLang implementation, both supplied llama.cpp pull requests, and the current structure of GEM 16. Existing behavior is distinguished from proposed implementation. File names and APIs introduced below are proposals unless explicitly identified as existing.

## Next five native integration steps after the K3 build

Use the completed K3/FP8 text artifact and its compact Python replay as the numerical baseline. The published checkpoint supplies a separate measure of quantization loss. Section 19 describes the earlier bring-up batch. Commit each verified implementation slice locally on the working branch, with its proportional tests.

1. **Load the checkpoint and plan one resident GPU session.** Add an experimental C++ target under `engines/inkling/` with inspect and load modes. Validate the v1 manifest, hashes, tensor dimensions, Mul1 K3 payloads, signed FP16 sidecars, row-scaled FP8 tensors and tokenizer. Map 24 weight owners to 48 visits. Budget visit-local K/V and short-convolution state, loop banks, activations, workspaces and desktop reserve before allocating. Acceptance requires successful loading from the compact directory alone on the RTX 5080 Laptop, rejection of a malformed shard and a measured resident-weight footprint.
2. **Prove the native operators on one complete routed block.** Reuse the tested Trellis tile codec and H128 primitives. Provide Inkling kernels for hidden width 2,304 and expert width 1,152. The Gemma kernels have specialized 2,816/704 geometry. Cover FP8 projections, sigmoid top-8 selection among 128 experts, the softcapped activation, routing weight before down-input quantization, and the source activation scales. Compare selected IDs, weights and projection outputs with frozen compact-replay fixtures from both source-precision regions. Require direct execution from packed GPU weights.
3. **Run native prefill and stateful decode through all 48 visits.** Implement prelude, three core passes, coda, residual snapshot restore, message banks, relative-position attention, sinks and short convolutions. Start with explicit INT8 K and V, recording the scale convention. The 40 local visits use 1,024-position rings and the eight global visits retain full history. Compare against a reference using the same cache encoding, then measure the cache approximation against the stateless compact replay. Exercise token-by-token, whole and chunked prefill, pass boundaries, ring wrap and reset. Acceptance requires multi-token CLI generation and bounded recurring allocations.
4. **Make the qualified text workflow usable in GEM 16.** Connect the native session to explicit model selection in the CLI, server and Studio. Verify tokenizer IDs, chat template, the 200,058 valid output logits, sampling, EOS, streaming, cancellation and request isolation. Establish the single-slot functional baseline by actually filling 64,512 prompt positions and generating 1,024 tokens. Record peak VRAM, remaining desktop headroom, retrieval and a coding task. Run existing profile regressions at shared integration boundaries.
5. **Optimize measured bottlenecks and qualify longer contexts.** Freeze input IDs, output length, cache format and timing boundaries. Measure prefill throughput, time to first token, decode throughput and peak VRAM separately. Profile K3 decode, grouped expert prefill, FP8 projections and attention. Test fusion, memory layout or CUDA graphs where the profile justifies them. Accept a change after numerical checks and an end-to-end improvement against its measured parent. With the same artifact, qualify 131,072, then 200,000 and higher positions as memory and quality allow. Compare FP8 K/V with INT8 K/V as an explicitly selected profile. Report the largest physically filled and quality-passing capacities separately.

### Native runner for steps 1–3

Steps 1–3 are implemented through `2fc9a93`. Step 4 owns product integration and the first physically filled 64K run.

The standalone `inkling-run` target executes the calibrated checkpoint on SM120. All 24 physical layers reside on the GPU and serve the 48 visits. Each selected expert reads Mul1 K3 tiles directly. The large non-expert matrices use the artifact's row-scaled FP8 representation. Residual banks, controllers, norms and activation rounding follow their respective checkpoint contracts. The runtime accepts token IDs and supports single-slot greedy generation. The raw-text wrapper verifies the tokenizer digest and passes IDs to the same binary.

From the repository root, build the runner and generate a short continuation using the local tokenizer environment.

```sh
cmake -S engines/inkling -B build/inkling-native -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/inkling-native
compact=models/checkpoints/inkling-2-mini-k3-fp8-v1
build/inkling-native/inkling-run load "$compact" 65536
PYTHONPATH=third_party/cache/inkling-reference/deps:third_party/cache/inkling-reference/site \
  third_party/cache/unsloth-nvfp4-env/bin/python engines/inkling/run_text.py \
  "$compact" "The capital of France is" --capacity 65536 --new-tokens 8
```

The 40 local visits each have a 1,024-position ring at full capacity. Eight global visits each retain their entire history. One visit-position takes 2,112 bytes for K and V together, including one FP16 scale for each 64 signed INT8 values. At 65,536 positions the GPU reserves 1,193,803,776 bytes for K/V and 10,872,322,464 bytes for weights. The runner preallocates its convolution histories, residual banks, attention scratch and cuBLAS workspace before exposing a session. Prefill currently processes tokens sequentially and skips the vocabulary projection on intermediate tokens of a chunk. Capacity counts consumed token positions, including generated IDs fed back into the session. On the RTX 5080 Laptop, the initialized 65,536-position session reported 3.99 GiB free after its warm-up dispatch. [Measured startup memory](benchmarks/results/inkling2-mini-k3/native-session-oracle-v1/native-load-64k.log)

For physical layers 6 and 20, the native block selected the same eight experts as the compact reference. The FP8 query projection, gate/up outputs, activated inputs, per-expert down outputs and combined block output matched exactly in both fixtures. The maximum absolute routing-weight difference was below 2.4e−7. [Operator comparison](benchmarks/results/inkling2-mini-k3/native-session-oracle-v1/native-operators.log)

The independent compact reference uses the Transformers reference causal convolutions and captures all 48 visit outputs and 200,058 logits at eight teacher-forced positions. Native and incremental INT8 reference agree on all eight greedy IDs. At the first six positions every visit output agrees exactly. Final-logit relative L2 at the last two positions is 0.03872 and 0.04060. In the same whole-prompt reference, encoding K/V changes the logits by a relative L2 of 0.04477 against the stateless baseline. The incremental INT8 reference has relative L2 of 0.03988 against that baseline. Each of the three reference runs selects the same eight IDs. The separate held-out conversion comparison below measures the effect of the checkpoint weights on 2,280 predictions.

A 1,030-token prompt followed by one generated token crossed the local ring boundary with the full model. Whole prefill and 97-token chunks gave identical final logits after reset. The attention operator also matched independent chronological CPU outputs at positions 0, 1,023, 1,024 and 1,030. A warmed five-token prefill and one-token decode recorded zero C++ heap allocations on the calling thread and zero CUDA allocation calls. Nsight recorded 576 packed K3 kernels and 288 INT8 cache writes across those six input positions. Physically filling 65,536 positions remains the acceptance test in step 4. [Native reference comparison](benchmarks/results/inkling2-mini-k3/native-session-oracle-v1/native-session.log) · [Full-model ring test](benchmarks/results/inkling2-mini-k3/native-session-oracle-v1/native-wrap.log) · [Nsight dispatch counts](benchmarks/results/inkling2-mini-k3/native-session-oracle-v1/native-profile.json)

To reproduce the two reference captures and native tests on the local checkpoint, run the following after the build.

```sh
export PYTHONPATH=.:third_party/cache/inkling-reference/deps:third_party/cache/inkling-reference/site
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
py=third_party/cache/unsloth-nvfp4-env/bin/python
results=benchmarks/results/inkling2-mini-k3
"$py" -m engines.inkling.native_oracle "$compact" "$results/native-operator-oracle-v1"
"$py" -m engines.inkling.session_oracle "$compact" "$results/native-session-oracle-v1"
build/inkling-native/inkling-validate-operators "$compact" "$results/native-operator-oracle-v1"
build/inkling-native/inkling-validate-session "$compact" "$results/native-session-oracle-v1"
build/inkling-native/inkling-test-ring
build/inkling-native/inkling-validate-session "$compact" --wrap
```

### Owner decision on single-request prefill, 22 November

This decision supersedes the earlier scheduling of physical long-context fills immediately after native session bring-up. Resume 64K and longer measurements only after the complete calibrated K3 model achieves at least **1,000 prompt tokens/s**. The preferred target is **2,000 tokens/s or higher**. Measure a single uncached prompt through all 48 visits with INT8 K/V and the output head. Keep input IDs fixed, synchronize both timing boundaries, report prompt length, samples, output quality and peak VRAM. Expert-only microbenchmarks and throughput aggregated across requests do not satisfy this gate. The initial serial 64,512-token prompt run was stopped after about 20 minutes. The subsequent tensor-prefill measurements below supersede that initial capacity status.

### Single-request performance baseline

Run `python3 -m engines.inkling.benchmark CHECKPOINT PROMPT.ids` from the repository root. Supply whitespace-separated tokenizer IDs. The default measures three runs of one warmed session with a reset before each run at capacity 65,536, with eight greedy outputs including any EOS. Prefill includes the last prompt position's vocabulary projection and a CUDA synchronization. Time to first token includes the host readback. Decode time covers the seven subsequent tokens. Telemetry samples total GPU usage (including the desktop) at approximately 100 ms intervals. The JSON includes each sample, output IDs, binary and input hashes, GPU and driver.

The initial workload uses the first 32 raw tokenizer IDs from `engines/inkling/native_main.cpp` at `2691c56`. On RTX 5080 Laptop, the scalar runner took 9.56 s for prefill and 2.10 s for the following seven outputs. A separate Nsight capture (eight prompt positions and four outputs) attributed 91.8% of GPU kernel time to K3 tiles. Against independent incremental compact INT8 inference the scalar path agreed on 63 of the first 64 teacher-forced code predictions, mean KL 0.00536. Generate native FP32 logits in tmpfs with `inkling-bench replay CHECKPOINT CAPACITY FILE < PROMPT.ids`; use `python -m engines.inkling.compare_replay CHECKPOINT PROMPT.ids FILE` in the offline reference environment. [Raw benchmark](benchmarks/results/inkling2-mini-k3/performance-v1/base-telemetry.json) · [Per-position quality](benchmarks/results/inkling2-mini-k3/performance-v1/baseline-quality.json)

### Explicit Tensor Core prefill for Inkling

Select `--tensor-prefill` on `gem16-chat`, `gem16-server`, `inkling-run` or `inkling-bench` to use the experimental SM120 path. The strict reconstruction path remains available. Server health reports the selected backend. Both execute the same resident calibrated K3 and FP8 checkpoint, all 48 visits and the same INT8 key/value cache. The single-token decode graph retains strict expert reconstruction.

Multi-token prefill groups up to 32 routed rows per expert. It applies the calibrated input transform to each source-quantized activation, contracts packed K3 in its rotated basis using FP16 Tensor Cores with FP32 accumulation, and applies the calibrated output transform. This moves rounding across the multiply compared with strict per-weight BF16 reconstruction. Dense projections and attention use BF16 matrix operands on chip. The staged K/V records use INT8 for both keys and values. Local rings commit a chunk after all of its queries have read the prior history.

On the RTX 5080 Laptop the integrated backend processed the 2,051-token coding prompt in 1.588–1.593 s, at 1,288–1,291 tokens/s, versus 72.437 s on the earlier strict parent. All four greedy output IDs agreed. Median throughput on independent 2,048-, 4,096- and 8,192-token ledger prompts was 1,320, 1,231 and 1,124 tokens/s, respectively. Each row measures one complete uncached prompt, synchronized through the last output-head projection, with the model warm at capacity 65,536. Peak GPU use including the desktop was 12,503 MiB. At 64 teacher-forced positions, both implementations matched the independent compact INT8 oracle on 63 top predictions. Mean KL was 0.00441 for the Tensor Core path and 0.00536 for strict. The simple ring fixture also checks every output component across both the local wrap and the global relative-position cutoff.

The 24 frozen 96-token windows contain 2,280 scored next-token positions. Relative to the publisher checkpoint, native K3 plus INT8 K/V agreed on 2,118 top predictions (92.89%), with mean KL 0.02249. The original and native path predicted the supplied next token correctly 1,398 and 1,401 times, respectively. Mean next-token negative log likelihood was 1.96288 for the original and 1.95527 for native. These measurements cover short coding windows. [Source comparison by window](benchmarks/results/inkling2-mini-k3/performance-v1/merged-source-heldout.json)

Use `python3 -m engines.inkling.benchmark CHECKPOINT PROMPT.ids --tensor-prefill --output 4` for timing. Add `--progress` to report synchronized completed prompt positions and decode progress on stderr, including the extra synchronization in the timed result. Use `inkling-bench replay-all CHECKPOINT CAPACITY OUTPUT.f32 CHUNK --tensor-prefill` for per-position diagnostic logits and the independent source comparison in `engines.inkling.compare_source_prefill`. The original Tensor Core router exhausted the 1,024-token output budget on the 2K ledger without a final JSON object. Keeping the protected router's strict FP32 reduction order recovered all three exact numbers and the canonical Python repair under the identical greedy budget, reaching EOS after 1,012 preceding tokens. The strict control also passed. With the packed input layout and reference router, median throughput was 1,515 tokens/s on the 2,051-token coding prompt and 1,297 tokens/s on the 8,192-token ledger. These short-prompt tests establish the entry condition for a measured 64K fill. [Matched retrieval and repair](benchmarks/results/inkling2-mini-k3/performance-v1/router-merged-score.json) · [8K samples](benchmarks/results/inkling2-mini-k3/performance-v1/router-ledger-8192.json) [Local raw samples and quality results](benchmarks/results/inkling2-mini-k3/performance-v1/)

### Measured physical context on RTX 5080 Laptop

At revision `3f98dbd`, a single uncached 64,512-token ledger prompt took 57.436 s (1,123 prompt tokens/s). The previous revision took 105.793 s (610 tokens/s) for the same IDs. With 1,024 greedy outputs, all 65,536 positions were physically consumed. The model returned the three exact release numbers and the Python repair `return i % n`, followed by EOS after 429 preceding output tokens. Peak total GPU usage was 12,521 MiB. CUDA reported 3.30 GiB free after generation. Two complete 32,768-token prefills took 23.425 s and 23.550 s. The 2,000 tokens/s target remains open. [Measured samples and reproduction](docs/evidence/inkling2-mini/prefill-sm120.json)

The same revision completed 130,048 prompt tokens and 1,024 outputs at capacity 131,072. It retrieved all three numbers and supplied the canonical code repair, with 2.27 GiB free. Prefill took 176.600 s (736 tokens/s). The next revision, `2d4b224`, shares INT8 K/V tiles across three query heads, batches the embedding lookup and preserves the protected router. It reached 2,006–2,011 tokens/s on the 2,051-token coding prompt, 1,614 tokens/s on 32,768 ledger tokens, and 1,324 tokens/s on 64,512 ledger tokens. Against the pinned publisher model it matched 2,112 of 2,280 teacher-forced next-token predictions with mean KL 0.02366. Of the actual next tokens the publisher predicted 1,398 correctly and GEM16 predicted 1,400. Both CLI and HTTP returned the expected arithmetic answer. Streaming, repeat sampling, concurrent admission, cancellation and disconnect passed. [Timings, model comparison and kernel dispatch](docs/evidence/inkling2-mini/prefill-sm120.json)

Revision `71f623d` completed 130,048 + 1,024 positions at 1,088 prompt tokens/s and 198,976 + 1,024 positions at 855 prompt tokens/s. Both requests retrieved all three numbers and returned the canonical Python repair before EOS. The 200,000-position run peaked at 14,545 MiB total GPU usage, leaving 1.33 GiB free after the final position. Global attention reuses packed BF16 query fragments and builds its multiply operands from the INT8 cache. Protected routing and strict single-token decode remain active. The 1,000 tokens/s speed gate has passed through the 131,072-position workload. The 200,000-position workload passed capacity and the ledger test. Its remaining speed gap is 33.77 seconds on the 198,976-token prompt. [Physical samples and answer scores](docs/evidence/inkling2-mini/prefill-sm120.json)

In Studio the explicit **Use experimental Inkling K3 with Tensor Core prefill** selection enables the fast backend. The server settings checkbox controls it for subsequent launches. Saved sessions retain their selected backend. On the CLI and server, use `--profile inkling2-mini-k3 --tensor-prefill`.

On the same 200K-tested binary, three runs of the 2,048-token ledger reached 2,073–2,079 tokens/s. The first 2,051 tokenizer IDs of the actual `session.cu` source reached 1,992–1,999 tokens/s. A repeated synthetic code-token sequence reached 2,019–2,027 tokens/s. The 32,768-token ledger reached 1,710–1,722 tokens/s and 64,512 ledger tokens took 44.05 s (1,465 tokens/s). At an independently tested startup capacity of 221,184, CUDA reported 0.99 GiB free. Physical fill and answer evidence currently extends to 200,000 positions. On the frozen 24-window source comparison the final binary again matched 2,112 of 2,280 original top predictions. The native CLI, server, Studio tests and installed-model 12B regression passed. [Final binary, samples, quality and dispatch](docs/evidence/inkling2-mini/prefill-sm120.json)

## Experiment status on 22 November 2026

The pinned original text/vision weight shard and tokenizer/config files are installed directly on the external SSD under `/mnt/PortableSSD/gem16/checkpoints/Inkling-2-Mini-6e7c824`. The full 19,526,019,168-byte shard passed its Hub SHA-256 check. File sizes, hashes and revision are in the [source lock](models/inkling-2-mini-source.lock.json). The external volume must be mounted when reading the source.

Run the [host inspector](engines/inkling/checkpoint.py) and the [offline K3 expert pilot](engines/inkling/k3_pilot.py) from the repository root:

```sh
model=/mnt/PortableSSD/gem16/checkpoints/Inkling-2-Mini-6e7c824
python3 -m engines.inkling.checkpoint "$model" --capacity 65536 200000
OPENBLAS_NUM_THREADS=4 python3 -m engines.inkling.k3_pilot "$model" --bin-dir build/Linux/blackwell-release/bin
python3 -m unittest engines.inkling.test_checkpoint
```

The inspector checked the 1,244 tensors and emits the 48 visits and logical payload budgets. The pilot unpacked expert 0 in NVFP4 layer 0 and MXFP8 layer 20. Independent PyTorch CPU reconstruction agreed for all 15,925,248 source values. The existing native K3 encoder processed both complete gate/up and down matrices per expert. On 32 seeded Gaussian inputs the reconstructed expert outputs had relative L2 errors of 0.219 and 0.231. These are uncalibrated weight-path diagnostics with an identity Hessian and unit routing weight. The [local pilot results](benchmarks/results/inkling2-mini-k3/expert-pilot.json) include the exact payload sizes and hashes.

### Complete experimental text checkpoint

The [complete local checkpoint](models/checkpoints/inkling-2-mini-k3-fp8-v1/checkpoint.json) was built from the pinned Mini revision. Its manifest SHA-256 is `443ab8c9310d041fef4967c7418a43c22d6ca650387d95bac27d466122be1af5`. The 25 weight shards occupy 10.126 GiB. With configuration, tokenizer and chat assets the payload is 10.150 GiB. The original shard stays on the external SSD. The build from the saved calibration to publication took approximately 72 minutes on the RTX 5080 Laptop.

Calibration used 16,384 tokens from 16 source and documentation files. Of 3,072 experts, 3,071 received calibration traffic. Layer 22, expert 123 used the same pooled physical-layer covariance as the other experts in that layer. Its nonzero source matrices were quantized in full. The experiment retains the exact inputs, original hidden states and per-layer covariances for subsequent comparisons. [Calibration snapshot and routing counts](benchmarks/results/inkling2-mini-k3/full-capture-v1/capture.json)

**Final teacher-forced comparison.** On 24 held-out windows from 12 files, every variant scored the same 2,280 next tokens. The native head and the FP8-derived head both used the checkpoint's 200,058 output tokens. The original head on the frozen hidden states reproduced the native baseline likelihood. The source-independent loader returned token 152717 (` Paris`) for `The capital of France is`.

| Evaluated weights | Same top-1 as original | Correct next tokens | Mean next-token NLL | Mean KL from original |
| --- | ---: | ---: | ---: | ---: |
| Published weights, packed source GEMMs | 2,280 | 1,398 | 1.962877 | 0 |
| Published weights, dense expert GEMMs | 2,159 | 1,404 | 1.964850 | 0.014146 |
| FP8 non-expert matrices only | 2,145 | 1,415 | 1.959056 | 0.015717 |
| K3 layers 6–9 | 2,145 | 1,404 | 1.958951 | 0.013540 |
| K3 layers 6–17 | 2,135 | 1,400 | 1.954692 | 0.020392 |
| K3 layers 0–17 | 2,134 | 1,411 | 1.951586 | 0.021025 |
| All 24 K3 layers, source dense matrices | 2,127 | 1,405 | 1.952063 | 0.023114 |
| Complete K3 + FP8 checkpoint | 2,132 | 1,401 | 1.956953 | 0.021404 |

The complete artifact retained 93.51% top-1 agreement. Its NLL was lower on eight of the twelve documents. The result measures short code and documentation continuations. No KV cache was allocated. Native resident execution, 8-bit K/V quality and physical 64K/200K+ capacity remain separate qualification milestones. [Complete paired scores](benchmarks/results/inkling2-mini-k3/full-capture-v1/quality-full.json) · [All K3 experts with original dense weights](benchmarks/results/inkling2-mini-k3/full-capture-v1/quality-experts.json) · [Standalone load](benchmarks/results/inkling2-mini-k3/full-standalone-v1.log)

**Weight audit.** The reader reconstructed all 24,461,180,928 routed weights. Relative L2 error was 14.7292% and cosine similarity was 0.989105 against the published source. Across the 1,570,406,400 FP8-converted weights, relative L2 error was 2.6450%. All 580 tensors copied at source precision matched byte-for-byte. A separate GPU/CPU inverse-transform comparison on four pilot matrices found a maximum FP32 absolute difference of 7.46e−9 and one BF16 rounding difference among 15,925,248 values. [Full per-layer audit](benchmarks/results/inkling2-mini-k3/full-capture-v1/weight-audit.json) · [Decoder cross-check](benchmarks/results/inkling2-mini-k3/full-decoder-v1.log)

The offline builder stores one shard for each of the 24 physical expert layers. The 48 visits share those physical weights. Each shard contains 128 K3 payloads per projection family and signed FP16 rotation scales. Gate and up occupy consecutive output ranges in the fused matrix. Codes use the GEM 16 Mul1 codebook (ID 2), input/output orientation and the existing packed 16×16 tile order. The text shard stores 146 large matrices as E4M3FN with one BF16 scale per output row. It preserves the smaller text tensors and the NVFP4 outer-scale metadata used to reproduce source activation arithmetic. The tokenizer, text/vision configuration, generation settings and chat template accompany the text weights. The manifest declares the vision tower omitted.

The builder calibrates on actual routed inputs across all visits using layer/family covariances, seed 0 and damping 0.025. A journal records completed shards and their hashes. A restarted build verifies its identity and each completed shard before continuing. It publishes the artifact through a directory rename when all required files are present. The standalone quality reader verifies the manifest, source assets, tensor schemas and payload hashes, reconstructs K3 weights for dense diagnostic GEMMs, and performs a stateless prefill. It accepts the compact checkpoint as its only weight input.

```sh
model=/mnt/PortableSSD/gem16/checkpoints/Inkling-2-Mini-6e7c824
capture=benchmarks/results/inkling2-mini-k3/full-capture-v1
compact=models/checkpoints/inkling-2-mini-k3-fp8-v1
py=third_party/cache/unsloth-nvfp4-env/bin/python
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
export PYTHONPATH=.:third_party/cache/inkling-reference/deps:third_party/cache/inkling-reference/site
"$py" -m engines.inkling.full_calibration "$model" "$capture"
"$py" -m engines.inkling.build_k3 "$model" "$capture" build/Linux/blackwell-release/bin "$compact" --workers 6
"$py" -m engines.inkling.compact "$compact" "The capital of France is"
for stage in control fp8 core4 core12 prefix18 experts full; do
  "$py" -m engines.inkling.validate_k3 "$stage" "$model" "$capture" "$compact" || break
done
"$py" -m engines.inkling.audit_k3 "$model" "$compact" "$capture/weight-audit.json"
```

Use fresh paths to reproduce the capture and build. The standalone prompt and validation commands also accept the existing artifact. The build accepts the same paths after interruption.

### Calibrated teacher-forced experiment

The [offline comparison](engines/inkling/calibrated_compare.py) quantizes all 128 experts in physical layer 6 (NVFP4 source, visited three times) and all 128 in layer 20 (MXFP8 source, visited once). Each expert gets K3 gate, up and down weights. Activations from the router-selected tokens form one covariance per physical layer and projection family, pooled across experts and visits. The calibration set contains 32 windows of 192 tokens. The evaluation set contains 16 windows of 96 tokens from eight different files, giving 1,520 scored next tokens. Both sets are raw code and repository documentation. The exact input IDs and source file hashes are in the run directory.

The [teacher](engines/inkling/reference_experts.py) uses the Transformers 5.24.0 Mini text graph, native block-scaled GEMMs on the packed NVFP4 and MXFP8 source experts and a stateless causal prefill. It replays identical prefixes and recomputes routing at each layer in each model. The diagnostic streams layers from the checkpoint and evaluates reconstructed K3 weights through dense BF16 GEMMs with the source activation quantizer. A separate control evaluates the original weights through that same dense path. The compact runtime, FP8 non-expert matrices, 8-bit KV and long-context quality require separate tests.

**Measured results.** The final replay validated the payloads and FP16 sidecars against their hashes and scored each variant on 1,520 actual next tokens. Each two-layer artifact occupies 732.94 MiB including sidecars. All 256 experts received calibration traffic. The least-used expert in layer 20 saw one routed token, which matters when considering a future per-expert calibration. The present experiment shares activation statistics within each layer and projection family.

| Weights in the two selected layers | Top-1 matches to packed source | Correct next tokens | Mean next-token NLL | Mean KL from packed source |
| --- | ---: | ---: | ---: | ---: |
| Published source, packed GEMMs | 1,520 | 919 | 1.998686 | 0 |
| Published source, dense control | 1,440 | 924 | 1.998696 | 0.012263 |
| K3, identity Hessian | 1,445 | 920 | 2.005037 | 0.013060 |
| K3, calibrated | 1,450 | 922 | 1.997727 | 0.012828 |

Calibrated K3 reduced NLL relative to identity K3 on six of eight held-out files. Against the matched dense source both candidates agreed at 1,448 positions. Calibrated K3 had mean KL 0.012997 there, versus 0.013248 for identity K3. Substituting only the three-pass core layer gave 1,445 top-1 matches to the packed source (95.07%). Substituting only layer 20 gave 1,505 (99.01%). Expand the core-layer comparison before estimating cumulative error across all 24 physical layers. Context capacity and generation quality at 64K and 200K+ remain unmeasured.

The conversion collected calibration statistics with the initial PyTorch NVFP4 activation packer. An independent SGLang SM120 check exposed a rounding difference in its row scaling. The final replay used explicit single-rounding division and the source row-scale multiplication order for every variant. At widths 2,304 and 1,152 the corrected packer matched every tested value byte and block-scale byte for both source formats on 137 probe rows per width. The measurements compare the published text weights on the local Transformers graph. Compatibility with a complete SGLang server is a separate check. The run directory retains the routing counts, the exact token IDs and both versions of the experiment code. [Final paired replay and per-window scores](benchmarks/results/inkling2-mini-k3/teacher-forced-20261122/matched-comparison.json) · [Conversion run and route counts](benchmarks/results/inkling2-mini-k3/teacher-forced-20261122/comparison.json) · [Source identities and packing checks](benchmarks/results/inkling2-mini-k3/teacher-forced-20261122/code-identity.json)

To repeat the conversions and replay the serialized weights using the local reference environment, choose a fresh output directory in the first command. Intermediate encoder files use RAM-backed scratch.

```sh
model=/mnt/PortableSSD/gem16/checkpoints/Inkling-2-Mini-6e7c824
out=benchmarks/results/inkling2-mini-k3/teacher-forced-repeat
py=third_party/cache/unsloth-nvfp4-env/bin/python
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
export PYTHONPATH=.:third_party/cache/inkling-reference/deps:third_party/cache/inkling-reference/site
"$py" -m engines.inkling.calibrated_compare "$model" build/Linux/blackwell-release/bin "$out"
"$py" -m engines.inkling.replay_calibrated "$model" "$out"
"$py" -m unittest engines.inkling.test_checkpoint engines.inkling.test_calibrated_compare
```

## Branch handoff for 21 November 2026

The local review used `feat/sensenova-loop-9b` at `ea54ef6c0d2b71846354e6fc5622f82e3ee7dbd1` including its uncommitted SenseNova work. The older GEM 16 revision in Section 2 identifies the original upstream review. Start with [the first implementation batch](#19-suggested-first-implementation-batch) on the current checkout. The updated 21 November owner decision supersedes the K4-first plan. Compile one uniform Trellis 3 artifact for all routed experts and reuse it across context lengths. Use 8-bit storage for both K and V from the first Inkling session. For the compact candidate the owner also requests 8-bit non-expert weights wherever practical. Section 11.4 prices the large dense families separately from small routing and control tensors. The minimum qualification target is 65,536 total positions on one 16 GiB GPU. The stretch target is 200,000 positions and beyond, up to the largest context that passes memory and long-context quality checks. Sections 7, 10 and 11 carry these decisions through the build order and budget.

| Backend | What the branch provides | Integration boundary |
| --- | --- | --- |
| Gemma 4 | Public 12B Unified and 26B Compact Vision, plus the internal 26B NVFP4 rollback profile | Keep existing loaders, artifact IDs and hot paths. Share the checked Safetensors reader and validated numerical primitives where their contracts match. |
| SenseNova Loop 9B Preview | Experimental standalone text runner. 32 physical layers execute in 56 visits, with 14 attention caches and 42 Gated DeltaNet states. The hybrid default reads one resident copy of the ModelOpt NVFP4 matrices for W4A4 prefill and W4A8 decode. MTP is optional. | Follow the weight-owner/visit split, per-family memory accounting, bounded session and per-visit validation patterns. Its recurrent update, Sinkhorn routing, RoPE and draft verifier belong to SenseNova. |
| Inkling 2 Mini | Proposed sibling experimental text runner under `engines/inkling/`. Its 24 physical layers execute in 48 visits. Each visit owns KV and four short-convolution histories. | Give Inkling its own schedule, pass reset, message banks, relative-bias attention, sigmoid router, softcapped experts and artifact schema. Wire qualified backends into a common explicit model selection at the product boundary later. |

SenseNova's local measurements distinguish memory capacity from coding quality. At 208,000 total positions a D3 run filled a 206,976-token prompt and produced 1,024 IDs. Retrieval passed at two of three placements. The frozen raw two-file patch failed, although a separate native edit case succeeded. Carry those separate verdicts into Inkling qualification. [Session and visits](engines/sensenova/session.cuh) · [Memory planner](engines/sensenova/memory_plan.h) · [Per-visit comparisons](engines/sensenova/validation.cu) · [SenseNova long-context status](docs/plans/sensenova-loop-9b/CODING_LANGKONTEXT_16GB.md)

## Contents

1. [Recommended direction](#1-recommended-direction)
2. [Evidence and revision policy](#2-evidence-and-revision-policy)
3. [Which llama.cpp PR to use](#3-which-llamacpp-pr-to-use)
4. [The actual model contract](#4-the-actual-model-contract)
5. [GEM 16 integration architecture](#5-gem-16-integration-architecture)
6. [Loop execution and residual attention](#6-loop-execution-and-residual-attention)
7. [Attention and short convolutions](#7-attention-and-short-convolutions)
8. [Mixture-of-experts implementation](#8-mixture-of-experts-implementation)
9. [Checkpoint importer and compiled artifacts](#9-checkpoint-importer-and-compiled-artifacts)
10. [Precision and quantization strategy](#10-precision-and-quantization-strategy)
11. [The 16 GiB memory plan](#11-the-16-gib-memory-plan)
12. [Tokenization, reasoning, and tools](#12-tokenization-reasoning-and-tools)
13. [Implementation work packages](#13-implementation-work-packages)
14. [Validation and release gates](#14-validation-and-release-gates)
15. [Performance engineering](#15-performance-engineering)
16. [Vision, DSpark, and variable-loop extensions](#16-vision-dspark-and-variable-loop-extensions)
17. [Coding quality and Qwen comparison](#17-coding-quality-and-qwen-comparison)
18. [Risks, open questions, and decision checkpoints](#18-risks-open-questions-and-decision-checkpoints)
19. [Suggested first implementation batch](#19-suggested-first-implementation-batch)
20. [Source register](#20-source-register)

## 1. Recommended direction

**Implement Inkling 2 Mini as a separate model backend inside GEM 16. Use llama.cpp PR #32694 as the primary C++ graph and conversion reference, use SGLang as an independent semantic reference, and selectively borrow the useful mapping and test ideas from PR #32695.**

Inkling 2 Mini is not a Gemma 4 checkpoint and cannot be enabled by changing a model identifier, layer count, or tensor names. The similar total and active parameter counts hide substantial differences in the residual computation, attention, expert activation, temporal state, and execution schedule. GEM 16 can reuse its infrastructure and some numerical primitives, but needs an Inkling-specific model contract and forward path. [S1] [S4] [S5] [S10] [S11]

The first release should target:

- The released **fixed three-pass Mini checkpoint**, with 24 physical weight layers and 48 executed layer visits.
- Text input and text output, including the checkpoint's chat format, reasoning-effort setting, and tool-call protocol.
- One supported Blackwell GPU, batch size 1, and a minimum of 65,536 total positions. Use short runs for bring-up, then test 131,072, 200,000 and higher admitted capacities on the same K3 artifact.
- A correctness reference that can run with more memory or slower execution, followed by a separately validated compact artifact for 16 GiB deployment.
- Explicit preservation of the existing Gemma 4 execution paths and compiled artifact contracts.

The initial release should not depend on vision, DSpark speculative decoding, the separate variable-loop research checkpoint, multi-GPU execution, or a 1M-token context. These are follow-on features with separate correctness and memory requirements.

### 1.1 Main architectural decisions

| Decision | Recommendation | Reason |
| --- | --- | --- |
| Backend organization | Add an Inkling-specific backend and dispatch variant | GEM 16's existing Gemma contracts encode different mathematics and shapes |
| Primary llama.cpp reference | PR #32694 at the pinned revision below | Clear model-specific loop implementation, grouped message queries, explicit loop precision protection |
| Independent oracle | Pinned SGLang implementation; supported Transformers revision as an additional reference once resolved | Backend agreement alone does not prove model correctness |
| Weight ownership | 24 physical layer records | Repeated core passes reuse weights |
| Runtime state ownership | 48 visit records, each owning its KV and convolution history | Repeated applications have different activations and temporal histories |
| Pass transition | Restore the prelude residual snapshot; read previous-pass core outputs through message attention | Feeding the previous pass's final hidden state directly into the next pass changes the model |
| First quantization policy | Keep control, routing, normalization, relative-position, and convolution parameters at conservative precision | Their memory is small relative to expert weights, while mistakes can affect all subsequent computation |
| Compact weight format | New Inkling-specific compiled profile; investigate adapting GEM 16's Trellis machinery | Existing Gemma artifact layouts and calibration assumptions are not transferable without validation |
| Initial deployment | Fully resident single-GPU text inference | Avoid making correctness depend on partially integrated offload mechanisms |

### 1.2 What the Hugging Face article adds

The launch article confirms day-zero ecosystem support, describes the fixed-loop model and a separately trained variable-loop research model, publishes official IQ4_NL and Q8_0 GGUF options, explains reasoning-effort prompting, and describes a three-layer DSpark draft model. Its local demos support evaluating Mini as a coding model; they do not establish the quality or memory use of a new GEM 16 quantization. Its SGLang example and throughput measurements target datacenter hardware, so they must not become performance promises for a 16 GiB consumer GPU. [S2]

**The official IQ4_NL file is not itself a 16 GiB solution:** its observed size is 17,627,940,768 bytes, or approximately 16.42 GiB, before KV state and runtime workspaces. Section 11 therefore treats compact conversion as a separate engineering requirement. [S3]

## 2. Evidence and revision policy

### 2.1 Revisions examined

| Component | Examined revision or identifier | Role |
| --- | --- | --- |
| GEM 16 | `9952a5586eff94d26af5c8c642c6fd5b38ad22a6` | Existing engine and compiler contracts |
| llama.cpp PR #32694 | `d7cb78c913ca76062302e8ffb5996ba3a946e41b`, `pcuenca/llama.cpp` | Preferred loop implementation reference |
| llama.cpp PR #32695 | `6196d9802e0757a5218f16f91d9a6830793ba800`, `danielhanchen/llama.cpp` | Alternative generic loop mapping and conversion ideas |
| Shared llama.cpp base | `919794500475862f6768c353255469dc661cb734` | Separates existing Inkling support from PR additions |
| SGLang reference | `92e894ef904bfdb5c0cf2f2a541cbd4eec023573` | Loop, attention, convolution, routing, and controller semantics |
| Original HF checkpoint | `6e7c8248f75265bdd4fbab5273304243b5d8c2cb` | Observed repository revision; pin artifacts and tokenizer to this or a deliberately updated revision |
| Official ggml-org GGUF repository | `db61c5b492a6a034d986328d28274af0a439aa6c` | Observed file inventory and sizes |
| Hugging Face article source | `af9903ce63a870143c21eae710acbd7cc9f8a2c5` | Launch guidance and ecosystem context |

The PRs were open at inspection. #32694 was not marked draft and had a formal approval from CISC; #32695 was marked draft. The observed head checks were 28 successes for #32694 and 22 successes plus two failures for #32695, with the latter failures named `metal` and `python type-check`. CUDA checks reported success for both. The causes of those two failures were not established in this review. Status and CI are supporting context, not numerical validation. [S4] [S5] [S6] [S7]

Both PRs build on pre-existing Inkling 2 support in their common base. They mainly add the **Mini loop extension**. Copying only the changed lines would omit much of the attention, residual, convolution, MoE, and conversion implementation needed by GEM 16.

### 2.2 Rules for the implementation branch

1. Record exact source commits, checkpoint revision, tokenizer files, template hash, quantization metadata hash, and compiler revision in a small provenance manifest.
2. If either upstream PR changes or merges, review the new diff against this snapshot. Do not silently replace the numerical reference mid-validation.
3. Record full checkpoint file hashes or the authoritative content hashes supplied by the model host. Keep text, vision, and draft artifacts distinguishable.
4. Resolve and pin a Transformers version known to contain this newly released architecture before using it as an oracle. The article's API examples are not a package-version lock.
5. Label every result with precision, attention backend, context length, hardware, and pass count. A score without these fields is insufficient for comparing a local port.

## 3. Which llama.cpp PR to use

### 3.1 Comparison

| Area | PR #32694 | PR #32695 | Consequence for GEM 16 |
| --- | --- | --- | --- |
| Architecture identity | Adds `INKLING2_LOOP` and `src/models/inkling2-loop.cpp` | Reuses `INKLING2` and adds loop fields/helpers to shared model machinery | Prefer a separate GEM 16 model variant and backend |
| Stored block count | 24 physical layers; runtime expands state slots | 48 visits in metadata; physical tensors remain unique | Record physical layers and visits separately in the GEM manifest |
| State ordering | Original physical slots plus appended extra core slots | Chronological visit order | Either is valid; use an explicit schedule rather than arithmetic spread through kernels |
| Loop messages | Four query rows grouped per physical core layer | Two global query matrices, sliced into attention/MLP and K/V pairs | Grouping all four messages is a useful implementation pattern |
| Message computation | One grouped mix for four messages | Two mixes over the same bank | #32694 avoids duplicated graph work here; no measured speedup is claimed |
| Precision protection | Converter keeps loop tensors F32; quantizer excludes `.loop_` tensors | Queries protected, controller matrices follow ordinary quantization policy | Begin with protected controllers; lower precision only with evidence |
| Variable-loop research model | Accepts its metadata and configured pass counts | Converter rejects it | Keep it outside the fixed Mini MVP; this is not automatic adaptive halting |
| Save support | Explicitly disables generic model-save for this architecture | Extends saver logic for physical/logical mapping | Treat runtime session saving and model-weight export as separate features |
| Synthetic test | Very small two-pass, single-core-block case | Three passes over a multi-block core | Borrow the richer test shape from #32695 |
| Native source NVFP4 | Normal dequantization/conversion route | Adds an opt-in packed NVFP4 route | Interesting importer idea, but incomplete scale plumbing at the examined revision |

Sources: the pinned converters, runtime graphs, quantizer, saver, and tests. [S8] [S9] [S12] [S13] [S14] [S15]

### 3.2 Why #32694 is the better primary reference

The key abstraction is visible in the call `build_layer(cache_slot, physical_layer, ...)`: the physical layer determines weights and residual-block boundaries, while the cache slot determines temporal state. The separate loop graph makes prelude capture, core iteration, message-bank formation, and coda execution easy to audit. This is a good fit for a specialized engine whose current fast path is intentionally model-specific. [S8]

Its conservative handling of controller tensors also provides a safer starting point. All four cross-pass query types are assembled in the order Q, K, V, MLP. The graph computes those messages together and applies the controllers before the learned input norms. In later passes, even a sliding-window layer must normalize three distinct Q/K/V inputs, because the controllers have made those inputs different. [S8] [S12]

This recommendation is about implementation clarity and integration risk. It is not a claim that #32694 has better model quality, faster generation, or proven parity with the original runtime.

### 3.3 Findings that must influence the port

#### Finding A — the opt-in native NVFP4 route in #32695 is incomplete

The converter's `INKLING2_NVFP4_NATIVE=1` path repacks source E2M1 nibbles and E4M3 block scales, and emits an additional per-expert outer scale `amax / denominator`. For fused gate/up weights, it emits `blk.N.ffn_gate_up_exps.scale`. [S9]

The examined generic model loader loads optional scales for separate gate, up, and down expert tensors, but does not load this fused gate/up scale. Its normal complete-tensor check rejects unconsumed tensors. Independently, the Inkling graph's `build_moe_ffn` call omits the expert-scale arguments, whose defaults are null. Thus even the loaded down scale is not connected through that call. This is a concrete converter/loader/graph inconsistency in the **opt-in** route; it does not demonstrate a defect in the default dequantization route. No executable reproduction was performed. [S13] [S16]

**Port requirement:** preserve every block scale and outer scale, bind them before exposing weight records to the execution schedule, and validate reconstructed values and expert outputs. Do not adopt this path as an already working implementation.

#### Finding B — both PRs retain a partial-offload placement inconsistency

Both expand runtime layer/state counts to 48 but load physical tensors with block IDs 0–23. Shared device placement still computes its split using the expanded count, while tensor allocation indexes device placement with the physical block ID. For the examined code, setting `n_gpu_layers=24` produces a start index of `48 + 1 - 24 = 25`; none of the physical block IDs 0–23 fall in that GPU range. The output projection can be offloaded while all physical transformer blocks stay on CPU. [S13] [S17]

This is a source-demonstrable placement inconsistency and a performance concern, not an observed numerical failure. Full single-GPU offload avoids this specific example. It is shared by the two PRs and is therefore not a reason to rank one over the other.

**Port requirement:** weight placement belongs to physical weight records. Each visit's state placement must be explicit and compatible with that weight placement. A generic `layer` integer must never ambiguously mean both spaces.

#### Finding C — controller precision differs materially

#32694 protects loop tensors in both conversion and subsequent quantization. #32695 protects the global residual-query matrices through its naming rule, but its new controller matrices remain eligible for ordinary lower-precision conversion. This creates a risk to evaluate, not proof of a quality regression. [S12] [S14]

The 12 core layers' four controllers contain 28,311,552 parameters: 108 MiB in F32 or 54 MiB in BF16. The four query vectors per core layer add only about 0.42 MiB in F32. Saving tens of MiB here is a poor first tradeoff when expert tensors dominate storage.

**Port requirement:** preserve at least checkpoint controller precision. F32 storage and accumulation are useful for diagnostics; SGLang's optimized controller path includes specific BF16 rounding boundaries, so F32 alone must not be described as bit-identical to that reference. [S18]

#### Finding D — the existing tests are useful but insufficient

#32694's tiny loop fixture has only one layer in the core, two passes, and a residual block size of one. Its repeated layer is global attention. This does not exercise later-pass sliding-window Q/K/V divergence or nontrivial attention over multiple previous-pass core blocks.

#32695's fixture uses eight physical layers, a four-layer core, three passes, and two-layer residual blocks. That is a better shape for checking loop structure. However, its loop fixture occupies a test slot marked `moe=false`, so the generic host-expert test filter skips it. Neither fixture varies partial-offload counts in the way needed to reveal Finding B. [S15]

Both reuse backend consistency infrastructure. Agreement between CPU and CUDA running the same graph cannot detect a common semantic mistake. GEM 16 needs independent reference tensors and real-checkpoint comparisons in addition to backend tests.

#### Finding E — the GGUF layouts are incompatible

The two PRs disagree on architecture name, stored block count, loop metadata keys, controller tensor names, and packing of message queries. A file converted for one is not automatically usable by the other. A bridge could preserve expert payloads while rewriting metadata and repacking query tensors, but no such bridge is assumed here. [S8] [S9] [S12]

**Port requirement:** ingest the original checkpoint into a canonical GEM 16 representation. If GGUF import is added, identify its exact schema and conversion revision, then normalize it through an explicit adapter.

### 3.4 Additional robustness lesson

#32694 aliases extra visit layer structures before the generic loader finishes attaching optional scale metadata. That ordering deserves attention if extending it to formats with separate scale tensors. It is not a demonstrated problem for its ordinary reviewed GGUF conversion path. GEM 16 can avoid this entire class of issue by completing an immutable physical weight record first and letting visits hold references to that record, rather than copying partially populated layer structures. [S8] [S17]

## 4. The actual model contract

### 4.1 Fixed Mini configuration

The configuration should be checked explicitly at import time. The values below describe the examined release; they are not general defaults for all future Inkling models. [S1]

| Property | Required value or behavior |
| --- | --- |
| Architecture | `Inkling2LoopForConditionalGeneration` |
| Top-level / text model type | `inkling2_loop` / `inkling2_loop_text` |
| Physical decoder layers | 24 |
| Core | Physical layers `[6, 18)` |
| Passes | 3, fixed for this checkpoint |
| Executed visits | `6 + 3 × 12 + 6 = 48` |
| Hidden width | 2,304 |
| Query / KV heads | 24 / 8 |
| Head dimension | 128, local and global |
| Attention schedule | Five local layers followed by one global layer per six physical layers |
| Physical global layers | 5, 11, 17, 23 |
| Executed local / global visits | 40 / 8 |
| Local window | 1,024 tokens |
| Main decoder positions | Learned relative logits; no RoPE |
| Relative feature dimension / extent | 16 / 1,024 |
| Global position scaling | Floor 8,192; alpha 0.1 |
| Q/K L2 clip threshold | Approximately 22.627416998 |
| Relative-feature L2 clip threshold | 8 |
| Short-convolution kernel length | 4 |
| Residual block size | 6 physical layers |
| Residual-attention values | Normalized, as configured |
| Routed experts / selected experts | 128 / 8 |
| Shared experts | 0 |
| Expert intermediate width | 1,152 |
| Router | Sigmoid scores, selection bias, normalized selected weights scaled by 8 |
| Expert activation | Softcapped SwiGLU, gate cap 4 and up cap 25 |
| Loop controllers | Four per core layer; rank 64 |
| RMS epsilon | `1e-6` |
| Padded / valid vocabulary size | 201,024 / 200,058 |
| Final logit softcap | 30 |
| Model context ceiling | 1,048,576 tokens; independent of the deployable 16 GiB profile |
| Main checkpoint expert precision | Physical layers 0–19 use NVFP4; layers 20–23 use MXFP8, per source metadata |

The publisher lists 26.4B total parameters and 3.4B active, and also explains approximately 5.4B effective active parameters when repeated core computation is counted. Use the 48-visit schedule to reason about compute. Do not estimate decode speed from the 3.4B figure alone. [S19]

### 4.2 Why the Gemma path cannot be reused unchanged

The existing `ValidateGemma4Moe26BContract` encodes a 30-layer, width-2,816 Gemma model, different attention head dimensions and projection structure, a shared expert path, and Gemma-specific activations and normalization. Existing CUDA files also contain compile-time shape assumptions and layer-indexed caches. [S10] [S11]

Inkling needs, among other differences:

- Loop execution with cross-pass messages.
- Attention over residual blocks instead of an ordinary continuously accumulated residual stream.
- Query-dependent relative-position bias, clipping, a learned sink, and output gating.
- Four short-convolution paths and per-visit temporal history.
- Sigmoid-based routing with its specific bias and normalization rules.
- Softcapped SwiGLU rather than the Gemma expert activation.
- Independent text protocol and tokenizer handling.

The common 128-expert/top-8 pattern and the shared use of a 5:1 local/global schedule are useful structural similarities. They are not evidence of a shared architecture.

## 5. GEM 16 integration architecture

### 5.1 Extend dispatch after standalone validation

Start with standalone Inkling config validation and an explicit runner. The shared dispatch changes below belong to later product integration. Do not relax the current Gemma validator until it accepts Inkling, and do not reinterpret a Gemma compiled artifact as Inkling. Dispatch should select the backend before shape-specific allocation or tokenizer/chat initialization. [S10] [S11] [S20]

Recommended new names, subject to the repository's naming conventions:

```text
ModelVariant::kInkling2Mini
Inkling2MiniConfig
ValidateInkling2MiniContract
Inkling2MiniExecutionPlan
Inkling2MiniWeights
Inkling2MiniSessionState
Inkling2MiniCompiledManifest
```

### 5.2 Separate weights, visits, and state

Conceptual structures, not drop-in C++ for the current repository:

```cpp
struct InklingVisit {
    uint32_t logical_visit;       // 0..47, chronological execution order
    uint32_t physical_layer;      // 0..23, owner of immutable weights
    uint32_t core_pass;           // meaningful only when in_core is true
    uint32_t kv_slot;
    uint32_t conv_slot;
    bool in_core;
    bool global_attention;
};

struct InklingExecutionPlan {
    std::array<PhysicalLayerWeights, 24> weights;
    std::array<InklingVisit, 48> visits;
    // Separate physical weight placements and visit-state placements.
};

struct InklingSessionState {
    std::array<VisitKVState, 48> kv;
    std::array<VisitConvolutionState, 48> conv;
    // Position, sequence identity, and transactional state for supported reuse.
};
```

Store scale descriptors, quantization layout, tensor dimensions, and device placement in the physical weight owner. Freeze that owner after loading and validation. A visit references the completed owner; it must not independently own or duplicate expert tensors.

For the first GEM 16 implementation, use chronological visit IDs as cache slots. This makes logging, testing, and future DSpark capture indices easier to inspect. It is a deliberate implementation choice, not a requirement to reproduce #32694's appended-slot numbering.

| Chronological visits | Physical layers | Region / pass | Suggested KV and convolution slots |
| --- | --- | --- | --- |
| 0–5 | 0–5 | Prelude | 0–5 |
| 6–17 | 6–17 | Core pass 0 | 6–17 |
| 18–29 | 6–17 | Core pass 1 | 18–29 |
| 30–41 | 6–17 | Core pass 2 | 30–41 |
| 42–47 | 18–23 | Coda | 42–47 |

The physical-to-visit relationship is one-to-many. Temporal state must remain one-to-one with the visit and sequence. The existing Gemma attention planner assumes a different ownership relationship and should remain unchanged for Gemma. [S11]

### 5.3 Reuse boundaries

| Existing subsystem | Expected reuse | Required work |
| --- | --- | --- |
| Safetensors access and mmap support | High | Add Inkling tensor classification, precision metadata, and shape checks |
| GPU allocator, arenas, graph infrastructure | High at infrastructure level | New allocation plan and state lifetimes |
| Matrix/vector and packed-weight primitives | Potentially high | Verify supported dimensions, scales, accumulation, and activation formats |
| Trellis encoding/decoding machinery | Candidate | New model profile and calibration; no reuse of Gemma-specific manifests |
| Gemma attention kernel | Partial primitives only | New relative-bias/sink/clip/gate behavior and convolution integration |
| Gemma MoE fused path | Partial primitives only | New router and softcapped SwiGLU semantics |
| Tokenizer low-level implementation | Conditional | Confirm exact tokenizer compatibility and special-token policy |
| Gemma chat processor | Low | New Inkling renderer and response parser |
| Sampling/server plumbing | High | Correct EOS, reasoning channels, tools, context reporting |
| Gemma Assistant speculative model | No weight/model reuse | Separate DSpark implementation if later justified |

### 5.4 Existing files to inspect or extend

The list identifies architectural touch points, not instructions to insert Inkling mathematics into every Gemma file. [S10] [S11] [S20] [S21]

| Existing path | Planned treatment |
| --- | --- |
| `src/model/config.cpp` | Add or dispatch to a separate Inkling contract validator |
| `src/model/model_variant.cpp` | Recognize the new model architecture and explicit variant |
| `src/model/tokenizer_config.cpp` | Add model-specific tokenizer metadata handling |
| `src/cuda/engine/target_model.h` and `target_model.cu` | Audit reusable model loading and tensor bindings; add explicit Inkling loading without weakening existing Gemma contracts |
| `src/model/gemma4_26b_attention.cpp` | Use as an allocator/planner reference; preserve its Gemma contract |
| `src/cuda/engine/detail/gemma4_26b_common.inc` | Audit assumptions that must not leak into a new backend |
| `src/cuda/engine/detail/gemma4_26b_create.inc` and decode implementation | Reuse lifecycle patterns, implement Inkling allocation and execution separately |
| `src/cuda/moe/reference.cu` | Reuse relevant primitives, add independent Inkling reference operations |
| `src/cuda/moe/gemma4_26b_bindings.cpp` | Binding design reference; add Inkling bindings |
| `src/model/gemma4_26b_compiled_loader.cpp` | Format-validation design reference; add an Inkling loader |
| `src/model/gemma4_26b_trellis35.h` and `.cpp` | Reuse encoding ideas after shape and semantic audit |
| `tools/gem16_compile/profiles.py` | Register new explicit compiler profiles |
| `tools/gem16_compile/native_nvfp4.py` | Audit transferable packing code and scale conventions |
| `tools/gem16_compile/specs/trellis35-experts-v1.json` | Reference only; do not silently repurpose this Gemma spec |

For the standalone phase keep the model-specific code under `engines/inkling/`. For later shared product integration, candidate file families include `src/model/inkling2_mini_*`, `src/cuda/engine/detail/inkling2_mini_*`, `src/cuda/inkling2/`, and `tools/gem16_compile/inkling2_*`. Keep proposed file names separate from statements about what exists today.

## 6. Loop execution and residual attention

### 6.1 Three different forms of state

The implementation must distinguish:

1. **Temporal state:** KV and short-convolution history across token positions. Persistent per visit and sequence.
2. **Residual state:** completed block summaries and the current partial block for the tokens in the current decode step or prefill chunk.
3. **Cross-pass message bank:** outputs from the immediately preceding core pass, read by learned queries in the next pass.

The prelude snapshot belongs to residual state. Restoring it does not mean restoring or sharing another pass's temporal KV or convolution state.

### 6.2 Residual attention

For each token, a sublayer reads a learned mixture of completed residual-block summaries and the current partial block. The examined graph normalizes each source state, computes query dot products with a width scale of `1 / sqrt(2304)`, applies softmax over the source dimension, and mixes normalized values. [S8] [S22]

Conceptually, for available source vectors `s_i` and the sublayer's learned query `q`:

```text
n_i = rms_norm(s_i, epsilon=1e-6)
score_i = dot(n_i, q) / sqrt(hidden_width)
alpha = softmax(score over sources)
mixed = sum_i alpha_i * n_i
```

A global-attention layer has distinct residual queries for its Q, K, and V inputs. A local layer initially shares an attention residual input. Each MLP has its own residual query, and the final output has another query. Do not replace this with a normal residual sum.

The first attention layer is a special case: it has no earlier block/query mix and consumes the current embedding partial directly. Do not introduce another residual-mix normalization before that first attention layer. [S8] [S22]

At a six-layer block boundary, the preceding partial becomes a completed source and the new block begins with the current attention output. Inside the block, attention and MLP outputs accumulate into the current partial. Write a small independent state-machine reference before fusing this logic.

### 6.3 Exact pass reset and bank selection

For the released model, the prelude creates its residual state once. Each core pass starts from the same prelude partial and completed-block list. After pass 0 or pass 1, retain the two core block outputs needed to form the next pass's message bank. The next pass reads that bank through learned message queries; it does not directly continue the previous pass's residual stream. [S8] [S22]

Reference-shaped pseudocode:

```python
state = run_prelude(tokens_or_embeddings, temporal_state)
prelude = immutable_snapshot(state)
previous_core_bank = None

for pass_index in range(3):
    state = restore_residual_snapshot(prelude)
    for physical_layer in range(6, 18):
        messages = None
        if pass_index > 0:
            messages = mix_previous_core_bank(
                previous_core_bank,
                queries_for(physical_layer),  # Q, K, V, MLP
            )
        visit = schedule.lookup(physical_layer, pass_index)
        state = run_layer(state, visit, messages, temporal_state)
    if pass_index < 2:
        previous_core_bank = retain_core_block_outputs(state, prelude)

state = run_coda(state, temporal_state)
return output_projection(final_residual_mix_and_norm(state))
```

The helper `retain_core_block_outputs` must match the reference's exclusion of the prelude boundary partial. In the examined SGLang implementation, this corresponds to completed blocks after `len(prelude_blocks) + 1`, followed by the current partial. Test the bank contents directly; an off-by-one error can still produce fluent output.

A mutable shallow copy of buffer pointers is insufficient if later kernels overwrite the underlying prelude or bank storage. The memory planner must prove the lifetimes or allocate separate storage. Keep both the previous-pass bank and the current pass's residual state alive until the last consumer finishes.

### 6.4 Controller computation

Each core layer has four independent rank-64 controllers: Q, K, V, and MLP. For destination `x`, message `m`, and matrices `D`, `G`, `F`:

```text
z = concat(rms_norm(x), rms_norm(m))
h = D * z
gain = tanh(G * h)
forget = tanh(F * h)
x_next = (1 - forget) * x + gain * m
```

Required details:

- Normalize `x` and `m` separately before concatenation.
- Do not insert an activation after `D`; the reference has none there.
- `gain` and `forget` use `tanh`, not sigmoid. Their ranges permit behavior beyond a convex blend.
- Apply the controller before the learned attention or MLP input norm.
- Pass 0 has no cross-pass controller application.
- In passes 1 and 2, Q, K, and V inputs become distinct even for local attention; do not retain a first-pass shared-input optimization.
- Match the reference's rounding boundaries when claiming native numerical compatibility. The SGLang optimized controller explicitly casts normalized inputs and rank-projection results to BF16. [S18]

Capture debug tensors at: normalized destination, normalized message, rank projection, gain, forget, and final mixed input. This isolates gate errors from later attention or routing differences.

## 7. Attention and short convolutions

### 7.1 Implement a direct reference path first

Build the attention operator in clear stages before combining kernels. The main decoder does not use Gemma's rotary embedding path. Relative features do not enlarge the stored K/V head dimension: `d_rel=16` is a separate query-side feature used to construct attention bias. [S1] [S8] [S23]

For each visit:

1. Produce Q/K/V input vectors using residual attention and, if applicable, loop controllers.
2. Apply the learned input norms: a shared local norm on the first pass, separately applied local norms after controller divergence, or distinct global Q/K/V norms.
3. Project Q, K, V and the query-side relative feature R.
4. Apply the K and V short convolutions using this visit's temporal histories.
5. Apply learned Q scaling and L2 clipping; clip K; normalize V without a learned gamma; scale and clip R according to the reference.
6. Apply the position-dependent scaling to Q and R in global layers.
7. Construct query-dependent relative logits using the learned relative table and exact distance mapping.
8. Combine scaled QK logits, relative logits, causal/window masks, and the learned per-query sink.
9. Compute the weighted V sum, apply the sigmoid output gate, project the attention output, then apply its short convolution.
10. Update the residual-block state with the correct block-boundary behavior.

Use the reference's exact L2 clipping expression, epsilon location, tensor axes, and learned scale placement. L2 clipping is not interchangeable with RMS normalization. [S8] [S23]

### 7.2 Relative bias and sink

Global Q/R scaling is:

```text
tau(position) = 1 + 0.1 * log(max(1, (position + 1) / 8192))
```

Positions must be absolute sequence positions, including after chunked prefill or prefix reuse. Do not restart this factor at each chunk. [S8]

The learned sink participates in softmax normalization but contributes zero value. A numerically stable implementation can shift ordinary logits by the sink logit and use a zero-logit sink, as the examined llama.cpp code does. A masked token and the sink are different concepts; neither may accidentally contribute a value vector.

Port the relative-distance mapping from the pinned reference rather than inventing a bucket function. Required boundary fixtures include the current position, one token back, distances around the local window and relative extent, padded/out-of-range relative-table handling, and positions around 8,192.

Avoid permanently materializing a full `[heads, query_tokens, key_tokens]` relative-bias tensor in the optimized path. A tiled attention kernel should construct the needed bias inside its tile or use a bounded intermediate. This is a memory requirement for useful prefill, not just a speed optimization.

### 7.3 Short-convolution contract

There are four paths per visit: K, V, attention output, and MLP output. The kernel has four taps, and the persistent history contains the preceding three inputs for each path. Global K/V convolutions include input-dependent taps; local K/V and the output convolutions use the static form. [S8] [S24]

The reference combines a residual input with the convolution and applies a variance-related scale. In the examined llama.cpp formulation, the scale is `1/sqrt(K+1)` for the static form and `1/sqrt(2*K+1)` for the dynamic form, with `K=4`. Verify this together with tap orientation and current-token inclusion against the source; a reversed kernel can remain numerically plausible.

Do not recompute the dynamic taps from an arbitrary shared attention input. The K and V dynamic projections consume their respective normalized inputs, which can differ in later core passes.

Test:

- One-token decode with empty history.
- Sequences shorter than, equal to, and longer than the four-tap kernel.
- Prefill chunk boundaries of 1, 2, 3, 4, and larger sizes.
- Two different sequences interleaved in the same execution machinery if such scheduling is supported.
- Separate histories for the same physical layer in all three passes.
- Reset, cancellation, prefix reuse, and any rollback feature before enabling them in the server.

### 7.4 KV representation

Use an explicitly selected 8-bit cache from first decode, including the reference runner. Cover FP8 E4M3 and signed group-scaled INT8 (Q8), with separate K and V scales. Start operator fixtures with group size 64 and one two-byte scale per group per plane. Record conversion, saturation, zero-group handling and exact cache insertion points. Compare stored codes and scales with an independent CPU packer and compare attention outputs against its reconstructed rows. Full-precision intermediate fixtures can validate the pre-pack inputs. The owner excludes a resident BF16 KV path and automatic cache-format fallback.

Local state may use a 1,024-token ring. Reserve all global KV capacity during session setup. Verify logical position handling, ring wrap, and causal masking independently of physical storage offsets. Cache capacity and the model's advertised context ceiling are separate values.

## 8. Mixture-of-experts implementation

### 8.1 Router semantics

For router logits `r_e`, the examined implementation uses sigmoid scores. The correction bias affects expert selection, while the actual selected weights are derived from the original scores and then normalized and multiplied by the route scale. [S25]

```text
s_e = sigmoid(r_e)
selected = top8(s_e + selection_bias_e)
weight_e = 8 * s_e / sum(s_j for j in selected)
```

Keep the correction bias out of the weight numerator and denominator. Do not substitute the existing Gemma softmax router. Preserve the reference's tie behavior as far as practical, and include exact or near ties in router tests. Record selected expert IDs and weights at every physical layer and pass during diagnostic runs.

The displayed normalization is a mathematical description. The pinned SGLang route kernel implements a stable log-sigmoid/log-sum-exp equivalent over the selected original logits. Preserve that stable evaluation for very negative logits; an arbitrary denominator floor or underflowing direct sigmoid can change the result. [S25]

There are no shared experts. Do not leave a Gemma shared-expert output or scaling factor in the fused result.

### 8.2 Expert activation

For gate projection `g` and up projection `u`, implement:

```text
g_soft = 4 * tanh(g / 4)
u_soft = 25 * tanh(u / 25)
activation = g_soft * sigmoid(g) * u_soft
```

The sigmoid uses the original `g`. Replacing it with `sigmoid(g_soft)` changes the function. This is a high-value unit test because ordinary SwiGLU or a superficially similar capped implementation may still generate coherent text. [S25]

Apply the down projection and expert weighting in the reference order, including every quantization scale. Then run the MLP output short convolution and add the result into the current residual partial.

In the native SGLang path, the selected expert's routing weight is folded into the softcapped activation **before activation quantization for the down projection**. Moving that multiplication after the down projection is algebraically equivalent in exact arithmetic, but not equivalent when the activation is quantized. Keep this ordering explicit in the native precision profile. [S25]

### 8.3 Fused kernels and source layout

Source `w13` weights interleave gate and up rows. Both examined converters deliberately separate/reorder those rows. Importer layout and kernel interpretation must agree; shape checks alone cannot detect swapped gate/up rows. [S9] [S12]

The matrix dimensions are compatible with some common tiled operations, but this does not prove compatibility with GEM 16's existing kernel specializations. Audit hidden width 2,304, intermediate width 1,152, packed strides, vector alignment, scale layouts, and split-K assumptions. Enable a specialization only after numerical tests cover its supported dimensions.

## 9. Checkpoint importer and compiled artifacts

### 9.1 Canonical import stages

1. Read raw `config.json` and the checkpoint's quantization metadata. Avoid transformations that silently inject architecture defaults or overwrite the source layer schedule.
2. Resolve the tensor inventory from the safetensors index and classify text, vision, draft, control, and scale tensors.
3. Validate names, shapes, dtypes, expert counts, and scale companions before allocating the compiled artifact.
4. Normalize naming into an Inkling-specific canonical representation.
5. Reorder interleaved gate/up rows and convolution taps only where the source/target layout requires it.
6. Preserve a reversible description of the original quantized weights, including both block and outer scales.
7. Emit a diagnostic artifact and, later, an explicitly different compact deployment artifact.
8. Verify the artifact by independently reconstructing selected tensors and comparing actual operation outputs.

Stream expert conversion in bounded chunks. Do not materialize all expert tensors as FP32 simultaneously. The llama.cpp converters already show a useful per-expert/per-row chunking pattern. [S9] [S12]

### 9.2 Quantization metadata is part of the model

For NVFP4 experts, preserve:

- Packed E2M1 codes and their nibble order.
- E4M3 block scales.
- Per-expert `amax`.
- The outer-scale denominator.
- The logical matrix dimensions and the original gate/up ordering.

The conceptual reconstructed weight includes the product of the decoded E2M1 value, the local E4M3 block scale, and `amax / denominator`. Losing the last factor is not an innocuous format change.

For MXFP8, preserve E4M3 weight values and UE8M0 scale interpretation, including invalid-code checks. Derive the actual stored block shape from weight and scale tensor dimensions. The examined converters accept stored per-row blocks of `(1,16)` for NVFP4 and `(1,32)` for MXFP8, and warn when descriptive metadata disagrees. Do not blindly assume a metadata block shape is the serialized layout. [S9] [S12]

### 9.3 Manifest contents

The compiled manifest should include at least:

| Category | Fields |
| --- | --- |
| Identity | Model family, checkpoint revision, source hashes, compiler version, artifact schema version |
| Contract | Widths, heads, experts, activation, normalization, position behavior, valid vocabulary |
| Loop | Physical count, visit count, core bounds, fixed pass count, schedule hash, controller rank |
| Tensor entries | Logical shape, physical layout, data type, alignment, offsets, bytes, checksum |
| Quantization | Source scheme, deployment scheme, block shapes, scale formats, outer scales, calibration provenance |
| Runtime | Supported compute capabilities, cache formats, permitted context profiles, required kernel capabilities |
| Protocol | Tokenizer/template hashes, special-token IDs, supported input modalities |
| Validation | Reference revision, fixture version, passed gates, unresolved limitations |

Reject incompatible artifacts with precise errors. A Gemma artifact, an alternate GGUF loop layout, or an unsupported future Inkling configuration should not reach a shape-specialized kernel.

### 9.4 Import validation checklist

- Every required text tensor is consumed exactly once; every skipped vision/draft tensor is intentionally classified.
- Unexpected tensors, missing scale companions, non-finite scales, invalid exponents, and malformed loop configs fail early.
- Canonical query order is Q, K, V, MLP.
- Physical weights appear once in the artifact despite repeated visits.
- All optional scale metadata is attached before visit references are constructed.
- Token IDs in the padded vocabulary are excluded from sampling.
- Roundtrip inspection preserves the manifest and tensor semantics, even when a runtime does not support exporting weights.

## 10. Precision and quantization strategy

### 10.1 Separate three questions

**Question 1: Are the stored weight values preserved?** A native packing conversion can preserve source E2M1 codes and scales exactly.

**Question 2: Are the runtime operations preserved?** Native source inference also depends on activation quantization, scale selection, accumulation, rounding, and operation ordering. Preserving weight bytes alone does not reproduce that computation.

**Question 3: Does a compact artifact preserve useful coding quality?** A new 3–4 bit weight representation or FP8 KV cache requires task-level evaluation after tensor-level correctness is established.

Keep these questions separate in artifact names, tests, and release notes. [S9] [S18] [S25]

### 10.2 Proposed profiles

These profile names are proposals, not existing GEM 16 commands.

| Profile | Purpose | Memory expectation |
| --- | --- | --- |
| `inkling2-mini-reference` | Clear reference computation using source-reconstructed weights and explicitly selected 8-bit KV | May require a larger GPU, CPU execution, or layerwise testing |
| `inkling2-mini-native` | Preserve original mixed NVFP4/MXFP8 weight representation and implement its runtime semantics | Useful fidelity/performance baseline; not assumed to fit 16 GiB |
| `inkling2-mini-compact` | New compact expert format plus validated cache/workspace plan | Candidate for 16 GiB deployment, conditional on measurements |
| `inkling2-mini-compact-vision` | Add separately qualified vision encoder/projector | Later release with a separate peak-memory budget |

### 10.3 Compact profile investigation

The existing Trellis35 machinery is a credible starting point because GEM 16 already optimizes mixed 3/4-bit expert storage. However, its current model layouts, shape tables, source assumptions, and calibration are specific to Gemma. Create an Inkling profile rather than changing the meaning of the Gemma profile. [S21]

Evaluate the following in order:

1. Keep small control and routing tensors at BF16/F32.
2. Measure the exact bytes of non-expert weights and unavoidable runtime buffers.
3. Encode every routed gate, up and down matrix at K3 across all physical layers, including the four source MXFP8 layers. This supersedes the original open-ended rate selection. Uniformity applies to the routed experts. Use the source non-expert dtypes for the diagnostic comparison. For the compact candidate convert the two vocabulary matrices and the six large attention projections to 8-bit weights as detailed in Section 11.4. Verify representative K3 expert reconstructions and projection outputs before full conversion. Consider higher rates later only if matched tests identify a material expert-quantization quality loss.
4. Use calibration data representative of coding, tool use, long prompts, and different reasoning efforts.
5. Include all three core passes in calibration. The same physical expert weights are reused under different activation distributions; calibrating only pass 0 is insufficient.
6. Treat the four source MXFP8 expert layers as candidates for special handling, not automatically expendable precision. Measure sensitivity by physical layer and pass.
7. Quantize embedding and output projection independently. Confirm embedding-row reconstruction and teacher-forced output logits, including near-tie top tokens. Test the attention projection change separately before combining both conversions with K3. Preserve the source output arithmetic at the unembedding boundary.

The source checkpoint is already quantized. Reconstructing its values and quantizing them again introduces additional error relative to that source. Do not present a compact artifact as equivalent to a hypothetical unquantized training checkpoint.

The expert matrices alone contain `24 * 128 * 3 * 2304 * 1152 = 24,461,180,928` logical parameters. Their ideal raw payload would be 8.543 GiB at three bits, 9.967 GiB at an average of 3.5 bits, or 11.391 GiB at four bits. These figures exclude block scales, format overhead, non-expert weights, and runtime memory. They explain why a carefully designed compact profile is plausible, while also showing why a generic “26B at four bits” estimate is insufficient. This is arithmetic from the model dimensions, not an achieved artifact size. [S1]

### 10.4 Qualify remaining non-expert families separately

Retain conservative precision for routers and correction bias, residual/message queries, controller matrices, norms, clip scales, relative-bias tables, and short-convolution parameters. Some of these are small enough that aggressive compression offers little memory benefit. Evaluate 8-bit conversion of these remaining families one at a time against fixed prompts and all three passes. Keep an explicit source-precision exception in the manifest for each family awaiting qualification. The large relative-feature projection `wr_du` is included in the dense candidate below, while the small relative-bias tables and clip scales stay in the control group.

For the native path, implement the checkpoint's activation transforms and scale-selection rules explicitly. Reusing a generic `NVFP4` or `FP8` label from Gemma is insufficient if its block shapes or scale conventions differ. Test representative values around quantization boundaries, saturation, zero, subnormal behavior, and invalid codes.

The examined `hf_quant_config.json` declares the following native activation requirements. Keep this metadata alongside the tensor inventory rather than reducing it to a single model-wide precision label. [S29]

| Expert compute scheme | Activation format | Activation grouping | Scale representation / rule |
| --- | --- | --- | --- |
| NVFP4 | E2M1, nearest rounding | Per-token amax; blocks of 16 | E4M3FN scales; `fouroversix_mae` scale selection |
| MXFP8 | E4M3, nearest rounding | Blocks of 32 | UE8M0 scales |

The source metadata also distinguishes compute and output dtypes for other tensor families; notably, the unembedding has a declared F32 forward output. Preserve these distinctions in the native reference contract and validate actual stored block dimensions as described in Section 9.2.

### 10.5 Avoiding an oversized development dependency

A 16 GiB end user should not need to hold a full FP32 model to compile the compact artifact. Stream and write compiled tensors incrementally, with a resumable manifest and deterministic per-tensor checksums. Numerical development may use a larger reference machine, but this requirement must be distinct from the final deployment requirement.

## 11. The 16 GiB memory plan

### 11.1 Observed artifacts are reference points, not runtime budgets

The observed official files have the following on-disk sizes. Decimal GB and binary GiB are deliberately shown separately. The GGUF projector files are additional artifacts, and the main checkpoint's vision components must be classified before computing a text-only artifact budget. [S3] [S26]

| Artifact | Bytes | Decimal GB | Binary GiB |
| --- | ---: | ---: | ---: |
| Original main safetensors file | 19,526,019,168 | 19.526 | 18.185 |
| Official `Inkling-2-Mini-IQ4_NL.gguf` | 17,627,940,768 | 17.628 | 16.417 |
| Official `Inkling-2-Mini-Q8_0.gguf` | 27,820,099,264 | 27.820 | 25.909 |
| Official `Inkling-2-Mini-BF16.gguf` | 52,226,509,504 | 52.227 | 48.640 |
| Official BF16 vision projector file | 641,805,984 | 0.642 | 0.598 |
| Official Q8_0 vision projector file | 345,910,944 | 0.346 | 0.322 |

The original index reports 19,525,870,752 bytes of tensor payload; the slightly larger file includes its header. A BF16 GGUF reconstructed from an already quantized source is not evidence that an original unquantized training checkpoint has been released.

Neither an on-disk size below 16 GiB nor a file labeled “4-bit” proves that inference fits. Weights can need repacking or staging, and runtime state, workspaces, graph capture, allocator alignment, and driver reservations consume additional memory. Conversely, selective text-only loading can omit optional components. Measure the actual resident artifact and allocation plan.

### 11.2 KV payload calculation

For batch size 1, 8 KV heads, head dimension 128, and 48 visits, the ideal ring-buffer KV payload is:

```text
KV_bytes(T, bytes_per_element) =
    2 * 8 * 128 * bytes_per_element
      * (40 * min(T, 1024) + 8 * T)
```

The factor 2 is K plus V. There are 40 local visits and 8 global visits. This assumes a bounded local cache, stores no extra relative-feature vector in KV, and excludes padding, per-block scales, page tables, rollback copies, and allocation overhead. It is a derived lower-level payload estimate, not a measured peak. [S1] [S8]

| Total positions | 8-bit K+V codes | Codes plus two-byte scales per group of 64 |
| ---: | ---: | ---: |
| 4,096 | 144 MiB | 148.5 MiB |
| 8,192 | 208 MiB | 214.5 MiB |
| 16,384 | 336 MiB | 346.5 MiB |
| 32,768 | 592 MiB | 610.5 MiB |
| 65,536 | 1,104 MiB | 1,138.5 MiB |
| 131,072 | 2,128 MiB | 2,194.5 MiB |
| 1,048,576 | 16,464 MiB | 16,978.5 MiB |

Both candidate formats use one byte per element. The scale column adds 2/64 of the code bytes. Alignment, metadata and temporary storage are additional.

### 11.3 Other state and workspace

Raw four-path convolution histories are relatively small. With K/V widths of 1,024 each, attention/MLP output widths of 2,304 each, three saved input positions, 48 visits, and F32 storage:

```text
48 * 3 * (1024 + 1024 + 2304 + 2304) * 4 bytes
= 3,833,856 bytes = 3.65625 MiB
```

That excludes batching, rollback storage, temporary dynamic taps, and alignment. It should still be counted explicitly rather than hidden inside a scratch estimate.

Prefill activations are more significant. One F32 hidden-state buffer for a 2,048-token chunk is 18 MiB. Several residual summaries, immutable prelude buffers, message banks, controller intermediates, and attention workspaces can be live together. A correct lifetime plan and chunked prefill are essential; freeing a bank early to save memory can corrupt later passes.

Do not allocate full-vocabulary logits for every prompt token during ordinary generation. Compute only the requested output positions, while retaining a diagnostic mode that can capture more positions for testing.

### 11.4 Single-request memory budget for 64K and longer contexts

The branch review read the pinned config, index and first 148,416 bytes of the sole Safetensors shard. All 1,244 tensor names matched the index and the contiguous data ranges totalled 19,525,870,752 bytes. Source expert payloads and their scales occupy 15,670,464,672 bytes. The independent BF16 embedding and output matrices together occupy 1,852,637,184 bytes, other text tensors 1,366,256,640 bytes, and vision 636,512,256 bytes. Source-precision non-expert text therefore contributes 2.998 GiB. This inventory checks metadata only. [Pinned checkpoint index](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/6e7c8248f75265bdd4fbab5273304243b5d8c2cb/model.safetensors.index.json) · [Pinned configuration][S1]

| Uniform expert rate or comparison | Ideal expert codes | Text weights before Trellis overhead | Space left from 16 GiB after 64K grouped 8-bit KV |
| --- | ---: | ---: | ---: |
| K3, first artifact | 8.543 GiB | 11.541 GiB | 3.347 GiB |
| Mean 3.5, later trade-off | 9.967 GiB | 12.965 GiB | 1.924 GiB |
| K4, arithmetic comparison | 11.391 GiB | 14.388 GiB | 0.500 GiB |

The last column subtracts 1,138.5 MiB of K/V codes and scales. It must cover Trellis sidecars, packing and alignment, convolution histories, residual/message banks, bounded prefill scratch, logits, CUDA/graph allocations, desktop use and free reserve. Carry the original proposed 0.75 GiB free reserve as a planning assumption until measured. K4 already misses that target at 64K under these assumptions. Moving from K3 to 3.5 consumes another 1.424 GiB of ideal expert codes. Its purpose would be quality recovery when K4 costs too much context.

**Revised compact candidate with 8-bit dense weights.** The table above uses source non-expert weights as the comparison point. The pinned header contains 3,217,923,072 BF16 bytes and 970,752 F32 bytes outside routed experts in the text model. The first conversion covers the separate input embedding and output matrix plus `wq_du`, `wk_dv`, `wv_dv`, `wo_ud`, `wr_du` and `gate_attn`. Together these occupy 3,140,812,800 BF16 bytes. With one FP8 E4M3 code per weight and a two-byte scale per stored row, the same matrices use 1,570,406,400 code bytes plus 1,326,336 scale bytes. Leaving the remaining 78,081,024 bytes in source precision gives **1.537 GiB total non-expert text weights** before alignment. This saves **1.461 GiB**. The format and scale grouping for weights are independent of the selected 8-bit KV format.

| Expert rate with 8-bit dense weights | Space left after weights and grouped 64K KV, before remaining costs |
| --- | ---: |
| K3 | 4.809 GiB |
| Mean 3.5 | 3.385 GiB |
| K4 | 1.961 GiB |

**K3 context budget.** On 21 November a fresh CUDA context on the RTX 5080 Laptop reported 15,684.94 MiB free. The table deducts K3 expert codes, the compact non-expert weights above, grouped 8-bit KV, and a further 768 MiB of free desktop headroom. Existing desktop use and the base CUDA context were already reflected in the probe. Check free memory again at session setup.

| Total positions (prompt + generation) | Grouped 8-bit KV, MiB | Budget left for additional allocations and peaks, MiB |
| ---: | ---: | ---: |
| 65,536 | 1,138.50 | 3,457.05 |
| 131,072 | 2,194.50 | 2,401.05 |
| 200,000 | 3,305.16 | 1,290.40 |
| 208,000 | 3,434.06 | 1,161.49 |

The last column must cover Trellis sidecars, alignment, convolution state, residual and message banks, prefill/decode workspace, CUDA modules, graphs and startup transients. As a sizing reference, two FP16 transform vectors per expert matrix family in the Gemma layout would take 47.25 MiB at Inkling dimensions, and the four FP32 convolution histories take 3.66 MiB. Price the actual artifact and peak concurrently live buffers before full conversion. Use bounded prefill chunks and tiled or online attention.

For comparison, the installed Gemma 4 26B Trellis35 target has FP8 E4M3 attention projection weights with BF16 row scales, NVFP4 for the shared dense MLP and physically tied vocabulary matrix, and BF16 for the router projection, norms and corresponding small parameters. The artifact lists 1,045 entries for the non-routed part. [Local Gemma non-routed manifest](models/checkpoints/google-gemma-4-26b-a4b-it-trellis35-w4a8-wp2/non-routed.json)

Compile the validated K3 weights once and record their artifact hash. Vary the session capacity with that artifact. First test 64,512 prompt tokens plus 1,024 generated, then 131,072 total positions and the 200,000 stretch case (198,976 prompt plus 1,024 generated). Above 200,000, try 208,000 and continue in measured increments while the plan admits the workload and the model context limit permits it. At the first failing step, narrow the interval between the last pass and first failure. Report the highest physically filled capacity and the highest capacity passing early/middle/late retrieval and the coding task separately. Measure free reserve at load, prefill and decode. Compare FP8 and INT8 KV with identical weights and input IDs.

### 11.5 Required memory report

For every qualified profile, record bytes for physical weights by family, scales, KV, convolution state, residual banks, controller scratch, attention workspace, logits, graph allocations, and staging. Record allocator-reported active/reserved peaks and device-reported free memory during:

- Loading and repacking.
- Graph capture.
- Longest supported prompt prefill.
- Chunk boundaries and local-cache wrap.
- Decode near maximum context.
- Request reset and a second unrelated request.
- Any supported state save/restore or offload operation.

Startup success is not the memory release gate. Prefill or graph capture may be the peak.

## 12. Tokenization, reasoning, and tools

### 12.1 Tokenizer compatibility is a first-class requirement

The current GEM 16 tokenizer configuration validator explicitly expects Gemma's tokenizer and control tokens. Add an independent Inkling configuration path. Verify the complete normalization, pre-tokenization, byte handling, merge rules, added tokens, and special-token behavior. Sharing the broad label “BPE” is insufficient. [S20]

Build golden token-ID fixtures from the pinned original tokenizer for:

- English and German prose, including umlauts and combining characters.
- Python indentation, C++ templates, JSON, shell snippets, and Markdown code fences.
- Tabs, multiple spaces, CRLF, trailing whitespace, and empty messages.
- Emoji and non-ASCII identifiers.
- Text that resembles special-token strings.
- System/user/assistant/tool sequences and tool JSON.

Require exact token-ID parity, not just visually similar decoded text. Padded vocabulary entries must never become sampled output tokens. Read stop and EOS behavior from the checkpoint's tokenizer and generation configuration instead of copying Gemma's stop IDs. [S1] [S27]

### 12.2 Chat and reasoning protocol

The supplied template uses Inkling role/content markers, inserts a numeric thinking-effort system message, and serializes tool declarations and calls. It does not use Gemma's turn markers. Implement a dedicated renderer or a verified compatible template path. Compare the exact rendered bytes and resulting token IDs with the original template. [S27]

The named effort mapping in the examined template is:

| Setting | Numeric value |
| --- | ---: |
| `none` | 0.0 |
| `minimal` | 0.1 |
| `low` | 0.2 |
| `medium` | 0.7 |
| `high` | 0.9, default |
| `xhigh` | 0.99 |
| `max` | 0.99 |

The template also accepts numeric values in `[0.0, 0.99]`. Preserve its formatting and validation behavior, including the special rendering of zero. The setting changes prompting; it does not change the fixed three-pass schedule. The model card also cautions that the lowest effort does not guarantee complete absence of reasoning. [S19] [S27]

### 12.3 Tool calls and streaming

Keep prompt rendering, output parsing, and tool execution separate. The model emits a request; GEM 16's inference engine should expose that request through its existing server/application contract.

Required cases include:

- A tool declaration followed by a generated call and a subsequent tool result.
- Multiple tool calls and correctly associated tool names/IDs.
- Parsed argument objects, with deterministic key ordering where the template requires it.
- Reasoning content followed by ordinary answer content or a tool call.
- Streaming chunks that split markers or JSON across boundaries.
- Truncated or malformed calls without silently executing a partial request.

The original template expects tool-call arguments as parsed objects, not JSON strings. If the OpenAI-compatible API receives a string representation, canonicalize it at the protocol boundary before rendering. Do not change the template's semantics merely to accommodate an existing Gemma parser. [S27]

### 12.4 Capability reporting

For the first release, report text and qualified tool support. Reject image, audio, DSpark, or variable-loop requests that the selected backend/profile does not support. Do not advertise those capabilities merely because the upstream checkpoint contains related weights.

Retain application-level generation limits and cancellation. These are needed for useful agent workflows and predictable resource use, especially when reasoning generation is long. The engine's model context limit, loaded cache capacity, and request output-token budget should be separate fields.

## 13. Implementation work packages

The sequence below provides concrete deliverables and exit gates. Work can proceed in parallel where dependencies allow, but optimization should follow a numerical baseline.

### WP0 — Freeze the model and capture the oracle

**Inputs:** pinned model files, source implementation, known working hardware/runtime.

**Tasks:**

- Create the provenance manifest described in Section 2.
- Resolve the supported reference runtime and exact dependency versions.
- Export tokenizer/chat fixtures and representative source tensor fragments.
- Instrument small operator fixtures and selected full-model intermediate captures.
- Capture a short prefill and several decode steps, including a tool prompt and a coding prompt.
- Record the reference precision mode and any activation quantization explicitly.

**Deliverables:** reproducible reference runner, fixture manifest, tensor captures, and reference logits.

**Exit gate:** fixtures can be reproduced from the pinned source; each capture identifies physical layer, chronological visit, pass, token position, dtype, and shape. A larger reference GPU may be used here; that does not change the final 16 GiB deployment goal.

### WP1 — Register model, config, and schedule

**Dependencies:** WP0's source contract.

**Tasks:**

- Add fixed-Mini identification to the standalone inspector. Defer shared backend selection to WP7.
- Add the separate config validator and supported-capability record.
- Construct the 48-record schedule and validate its one-to-many weight mapping.
- Add memory estimation with physical weights counted once.
- Register new sources and tests in the build system, including the appropriate CMake targets.
- Add clear rejection paths for unsupported model types or pass settings.

**Deliverables:** config parsing, execution plan, capability checks, schedule inspection output.

**Exit gate:** exact Mini config accepted; incompatible Gemma/Inkling configs rejected; every core weight layer has three visits and every other physical layer has one; there are 48 distinct temporal state slots and eight global visits.

### WP2 — Implement importer and diagnostic artifact

**Dependencies:** WP1 schema; WP0 tensor fixtures.

**Tasks:**

- Build the tensor inventory and naming adapter.
- Implement bounded source dequantization and/or native storage repacking.
- Handle interleaved `w13`, convolution orientation, relative projections, controller names, and query ordering.
- Preserve all block and outer scales.
- Add the new compiled manifest and loader.
- Preserve independent embedding and output weights.
- Validate checksums and reject incomplete artifacts.

**Deliverables:** deterministic importer, artifact inspector, diagnostic loader, byte accounting.

**Exit gate:** independently reconstructed sample tensors agree with the source; non-unit outer-scale fixtures pass; physical weight data is unique; no unexpected text tensor is ignored.

### WP3 — Implement unfused numerical operators

**Dependencies:** WP2 diagnostic tensors.

**Tasks:**

- Residual block state and learned residual attention.
- Previous-pass bank construction and four controller paths.
- Static and dynamic short convolutions.
- No-RoPE attention with clipping, V normalization, relative bias, sink, output gate, and global position scaling.
- Stable Inkling routing and softcapped SwiGLU.
- Final residual mix, norm, logit softcap, and valid-vocabulary restriction.

**Deliverables:** transparent CPU/PyTorch fixtures and CUDA reference kernels or compositions using existing primitives.

**Exit gate:** each operator agrees with an independent reference under a declared precision contract, including edge cases that distinguish Inkling from Gemma.

### WP4 — Assemble single-token decode and state

**Dependencies:** WP1 schedule, WP2 weights, WP3 operators.

**Tasks:**

- Allocate 24 physical weight owners and 48 visit-state records.
- Implement prelude capture, three core passes, and coda execution.
- Give residual snapshots and message banks explicit lifetimes.
- Add debug capture points and an execution trace keyed by visit and physical layer.
- Implement sequence reset and cancellation state cleanup.

**Deliverables:** uncaptured, diagnostic decode path.

**Exit gate:** short real-checkpoint sequences match the selected oracle within the measured numerical envelope; pass 1 and pass 2 use the correct prior bank and separate temporal history; resetting produces the same result as a fresh session.

### WP5 — Add prefill, chunking, and context management

**Dependencies:** WP4.

**Tasks:**

- Implement bounded prefill chunks and correct per-visit convolution carryover.
- Preallocate local rings and global KV storage for the admitted context. Advance logical lengths within the reserved arena.
- Keep positions absolute across chunks and reused prefixes.
- Avoid full prompt-by-vocabulary output allocation in ordinary generation.
- Add prefix reuse or state persistence only with a complete KV-plus-convolution state contract.

**Deliverables:** prompt prefill and continuation, tested cache management, accurate memory estimator.

**Exit gate:** full prefill, several chunk sizes, and token-by-token processing produce compatible logits; local-window boundaries and global scaling boundaries pass; no stale state leaks between requests.

### WP6 — Establish native precision and compact conversion

**Dependencies:** WP2 and WP5; quantitative reference from WP0.

**Tasks:**

- Finish native scale and activation handling where required by the chosen baseline.
- Add the Inkling-specific compact compiler profile and calibration runner.
- Reuse Trellis primitives only after the shape/layout audit.
- Calibrate across core passes, prompt types, and context lengths.
- Check uniform K3 against source-reconstructed experts and the pinned model oracle. Reuse the same compiled weights for all capacity runs.
- Compare FP8 and INT8 under identical weights and prompts. The baseline already stores both K and V at eight bits.

**Deliverables:** native baseline report, compact candidate artifact, precision and quality comparison.

**Exit gate:** compact numerical differences are attributable to intentional approximation rather than import/graph bugs; the candidate satisfies the weight budget or triggers a documented budget revision.

### WP7 — Integrate the server and chat workflow

**Dependencies:** tokenizer fixtures can start after WP0; final wiring depends on WP5.

**Tasks:**

- Implement Inkling renderer, stop handling, reasoning channels, and response parser.
- Add reasoning-effort request mapping and tool-call canonicalization.
- Preserve streaming and cancellation behavior.
- Report actual loaded context and profile capabilities.
- Add smoke coverage for existing Gemma profiles after dispatch changes.

**Deliverables:** usable text/chat/tool API and local coding-agent workflow.

**Exit gate:** exact template/token fixtures pass; a complete tool roundtrip works; unsupported modalities fail clearly; existing Gemma workflows retain their behavior.

### WP8 — Optimize and qualify the 16 GiB profile

**Dependencies:** WP5–WP7 correctness and compact artifact.

**Tasks:**

- Profile operator time and memory before selecting fusion work.
- Add bounded residual/message buffers and grouped message/controller kernels.
- Capture a static decode graph after pointer and state stability are established.
- Optimize attention bias generation and expert execution.
- Run the memory and coding qualification matrix on the intended 16 GiB GPU.

**Deliverables:** short-context smoke results and a pass/fail verdict for the 65,536-position minimum. Record 200,000 and higher capacities as stretch results, with measured reserve and retrieval/coding verdicts. A lower passing stage is diagnostic if 65,536 fails.

**Exit gate:** full resident inference remains within measured memory with headroom, survives repeated requests and long generation, and meets the predeclared quality criteria.

### WP9 — Optional extensions

Vision, DSpark, the research variable-loop checkpoint, wider hardware support, and deliberate offload modes each receive a separate feature gate. Their design should reuse the proven model representation, not bypass it.

### 13.1 Parallel work allocation

| Workstream | Early independent work | Main integration point |
| --- | --- | --- |
| Model/importer | Contract, manifest, scale decoding, source fixtures | Supplies immutable weights and precision metadata |
| Numerical kernels | Residual attention, controllers, shortconv, attention, router/activation | Supplies independently validated operators |
| Runtime/product | Schedule, state ownership, tokenizer/protocol, memory planner | Assembles a correct inference session and API |
| Quantization/performance | Begin with inventory and profiler design; calibrate after correct execution exists | Produces the final compact profile and qualified performance |

Treat the first reference-logit agreement and the first measured compact-memory fit as separate milestones. A runnable graph is not yet a qualified local coding engine.

## 14. Validation and release gates

### 14.1 Independent tests that catch the likely errors

| Test | Failure it should detect |
| --- | --- |
| Exact tokenizer/template fixtures | Gemma protocol leakage, whitespace or tool serialization differences |
| Source weight decode with non-unit scales | Missing outer scales, wrong exponent interpretation, nibble-order errors |
| Distinct gate/up row fixtures | Interleaved `w13` incorrectly reordered |
| Three-pass, two-core-block synthetic model | Wrong prelude reset, wrong bank boundary, third-pass errors |
| Repeated local layer with different Q/K/V controllers | Invalid shared local-input/norm optimization |
| Multiple bank sources and distinct query rows | Trivial softmax test concealing query-order mistakes |
| Static and dynamic convolution impulse tests | Reversed taps, wrong current-token inclusion, history ownership |
| Router bias and extreme-negative-logit fixtures | Bias accidentally changes weights, sigmoid underflow, wrong normalization |
| Softcap activation with large positive/negative inputs | Ordinary SwiGLU substitution or sigmoid of capped gate |
| Native routing-weight-before-quantization fixture | Moving a multiplication across a quantizer |
| Relative-bias, sink, and distance boundary tests | Positional indexing, softmax denominator, masked-value errors |
| Prefill/chunk/decode comparison | Cache update order and convolution carryover mistakes |
| Local ring wrap and absolute global positions | Storage index confused with logical position |
| Reset and unrelated second request | Stale KV, convolution, or residual state |
| Physical weight placement audit | Logical-visit count incorrectly controls weight residency |
| Graph-captured versus uncaptured decode | Stale pointers, hidden host dependencies, mutable metadata |
| Compact versus native/reference coding suite | Quantization damages practical task performance |

### 14.2 Tiny loop fixture

Use a small three-pass model with an eight-layer physical backbone, core `[2,6)`, residual block size two, both local and global core layers, and deliberately distinct controller/query values. This borrows the useful topology from #32695 but compares intermediates with an independent implementation.

Required assertions:

- The prelude residual snapshot is identical at the start of every core pass.
- The second pass reads only the first pass's intended core bank; the third reads only the second's.
- All four messages have the expected distinct values.
- The coda receives the final core pass's residual state.
- Reusing a physical weight does not reuse another pass's KV or convolution history.
- Changing a controller's selected query row changes the intended path and is detected.

Do not use this reduced model as evidence of full-checkpoint quality. Its purpose is to make structural mistakes observable and cheap to debug.

### 14.3 Numerical comparison policy

Use different requirements for different layers of the system:

1. **Exact contracts:** token IDs, shapes, byte-level native repacking, schedule mappings, tensor checksums, and integer position/state indices must match exactly.
2. **FP32 diagnostic operators:** use tight absolute/relative error checks on bounded inputs. An initial diagnostic target such as `atol=1e-5`, `rtol=1e-4` can be used where the arithmetic and reduction order justify it; investigate failures rather than globally relaxing tolerances.
3. **BF16/native operators:** establish an error envelope against the pinned reference, including its rounding and activation quantization. Compare normalized error, maximum error, and intermediate discontinuities such as expert choices.
4. **End-to-end reference path:** compare logits on fixed token sequences, including top-k rankings and distribution divergence. Free-running text alone is a poor diagnostic because one early token difference changes the rest of the sequence.
5. **Compact model:** quantify the intentional approximation using held-out likelihood/logit metrics and task outcomes. Do not apply an FP32 parity threshold to a deliberately lower-bit representation.

The example tolerances are proposed development targets, not publisher-certified thresholds. Freeze the final thresholds and fixtures before the release run, record near-tie cases, and report any accepted deviations.

### 14.4 Real-checkpoint matrix

At minimum, cover:

- Prompt lengths below and above the four-tap convolution span.
- Lengths around 1,024 for the local window.
- Lengths around 8,192 for global position scaling.
- The maximum context advertised by each compact profile.
- Text, source code, structured JSON, and tool-bearing prompts.
- Several reasoning-effort settings with identical fixed model passes.
- At least one multi-turn continuation and one reset to an unrelated conversation.
- Multiple prefill chunk sizes, including an awkward size that crosses attention/convolution boundaries.

Use teacher-forced identical token sequences for numerical comparisons. Separate input-model disagreement from differences caused by sampling, tool outputs, or different prompt rendering.

### 14.5 State feature gates

Do not expose a state feature merely because an existing Gemma path supports it:

- **Prefix reuse:** the restored prefix must include the correct per-visit convolution histories and positions, not just KV pages.
- **Session save/restore:** version the state schema and validate the model/artifact/schedule identity before loading it.
- **Rollback:** restore all affected visit states, including convolution history and local-ring metadata.
- **Speculation:** rejected tokens must leave the same state as target-only decoding at the accepted prefix.

If an initial profile does not implement one of these features, reject or disable that feature explicitly. Do not silently fall back to an incomplete state copy.

### 14.6 Release checklist

- [ ] New model contract and artifact schema validated.
- [ ] All tokenizer/chat fixtures pass exactly.
- [ ] Independent operator and loop fixtures pass.
- [ ] Real-checkpoint prefill/decode numerical comparison completed.
- [ ] Native scales and any activation quantization verified.
- [ ] Compact profile quality report completed.
- [ ] Peak memory measured through loading, capture, prefill, decode, reset, and repeated requests.
- [ ] Available-memory admission check leaves the declared reserve.
- [ ] Supported context lengths and features match the tested profiles.
- [ ] Existing Gemma profiles pass their relevant regression gates.
- [ ] Source revisions, artifact hashes, hardware, and known limitations documented.

## 15. Performance engineering

### 15.1 Measure before choosing fusion targets

The model executes 48 visits, including repeated expert, attention, and convolution work. The saved physical parameters primarily reduce storage; they do not eliminate the repeated computation. A kernel-launch-heavy reference path may therefore be slow even though the weight file is modest. [S1] [S19]

Measure time by operator family and by region: prelude, each of the three core passes, and coda. Separate prefill and decode. Record expert routing, attention, shortconv, residual mixing, controllers, output projection, and memory movement.

Prioritize based on the measurements, with these likely opportunities:

1. Prepare each previous-pass bank once, and compute its four message queries together.
2. Group or fuse the Q/K/V controller normalizations and small projections where their precision contract permits it. Apply the MLP controller at its later dependency point: its message can be prepared early, but its destination depends on the current attention result and MLP residual mix.
3. Fuse shortconvolution, clipping/normalization, and cache writing only after the unfused version is validated.
4. Integrate relative bias and the sink into a tiled attention implementation rather than materializing a large bias tensor.
5. Reuse existing expert matrix primitives where they support the new layouts, scales, and activation semantics.
6. Reuse buffers by lifetime and perform graph capture only after all captured addresses are stable.

These are hypotheses to profile, not claims of measured speedups.

### 15.2 CUDA graph requirements

A fixed three-pass schedule is amenable to graph capture, but capture must include the correct state update behavior. Keep weight bindings and scale descriptors immutable. Define how token positions, valid cache lengths, local ring positions, and output indices are updated between replays.

Do not capture an address to a temporary prelude snapshot or message bank that is subsequently reused for another purpose. If separate graphs are required for different prefill/decode shapes or cache regimes, include the graph's shape/profile identity in the runtime cache key.

Test captured versus uncaptured execution across initial tokens, local-ring wrap, long context, reset, and a second request. A graph that succeeds on its first replay is not sufficient.

### 15.3 Hardware qualification

The initial target follows GEM 16's current emphasis on Blackwell hardware. Qualify the exact GPU and compute capability used for deployment. The Hugging Face article's SGLang command uses an SM103-oriented configuration; that is not proof that every operator or resource choice transfers to GEM 16's consumer Blackwell target. [S2] [S10]

Audit shared-memory use, register pressure, instruction support, and available GEMM layouts for each new specialization. The reference controller implementation itself adapts some tile choices to shared-memory limits, illustrating why architecture-family names alone are insufficient. [S18]

### 15.4 Benchmark specification

Each result should contain:

| Field | Required information |
| --- | --- |
| Hardware | GPU model, reported VRAM, compute capability, power mode, driver |
| Software | GEM 16 commit, CUDA/toolchain, artifact and checkpoint hashes |
| Model profile | Weight format, KV format, fixed pass count, vision/draft state |
| Workload | Prompt tokens, generated tokens, batch/concurrency, reasoning effort |
| Latency | Time to first token, prefill time, decode time, inter-token distribution |
| Throughput | Prompt tokens/s and generated tokens/s reported separately |
| Memory | Load/capture/prefill/decode peaks and remaining reserve |
| Quality controls | Same prompt bytes, tokenizer, sampling settings, output budget |

Use at least short, medium, and long prompt lengths within the qualified profile. Record warmup separately. Include both a bounded synthetic workload for repeatability and realistic coding/tool prompts for usefulness. Compare against a pinned llama.cpp build only when the model/quantization differences are explicitly reported; otherwise the result is a system comparison, not a kernel comparison.

## 16. Vision, DSpark, and variable-loop extensions

### 16.1 Vision milestone

The checkpoint contains a distinct 23-layer vision transformer, width 1,024, with its own position handling and projector. Existing Gemma vision weights and preprocessing cannot be substituted. The main decoder's lack of RoPE does not imply the vision encoder lacks positional machinery. [S1] [S28]

Required work:

- Port the exact image processor, patching, merging, position treatment, and projector.
- Verify image token counts and prompt placement against the original processor.
- Preserve the distinction between raw text embeddings and already encoded image embeddings; the examined graph deliberately does not apply text embedding normalization to supplied image embeddings.
- Define a separate vision memory plan, including image-dependent temporary activations.
- Test at least one image, different aspect ratios, several image sizes, and multiple images if supported.
- Update capability reporting only after full image-to-text parity and memory qualification.

Loading or precomputing vision on another device may be an optional mode, but its latency and transfer behavior must be reported. The official projector file size is useful inventory data, not the complete peak cost of vision inference.

### 16.2 DSpark milestone

The Mini configuration includes a separate three-layer draft model. Its target captures are indexed by **chronological decoder visits**, specifically the inputs associated with visits 5, 23, and 41, plus the final normalized state at index 48. The main runtime must retain a correct mapping between these capture indices and its chosen cache-slot numbering. [S1] [S22]

Do not attach the existing Gemma Assistant weights to Inkling. DSpark has its own parameters and computation; the draft configuration includes RoPE even though the main decoder does not.

Implement this only after ordinary target decoding is stable:

1. Capture the exact target states expected by the draft, including the correct pre-layer residual partial rather than an arbitrary post-layer activation.
2. Load and validate the separate draft checkpoint and its precision contract.
3. Implement proposal generation and target verification.
4. Make acceptance/rejection restore all relevant target and draft state, including every visit's convolution history.
5. Compare accepted sequences and state with target-only execution under controlled sampling.
6. Measure draft acceptance, verification overhead, extra memory, and actual wall-clock benefit.

The blog's B300 throughput experiment is evidence that the feature is worth investigating, not a prediction for a 16 GiB GPU. DSpark should remain optional if its added weights/state consume the compact profile's memory reserve or if verification overhead removes the benefit. [S2]

### 16.3 Variable-loop research checkpoint

Treat `thinkingmachines/TML-d24-varloop-research` as a separate model/profile. Its training supports changing the configured pass count; reducing the released fixed Mini checkpoint's pass count is not thereby a supported operation that preserves its intended computation. [S2] [S8]

For the same physical layout, one, two, and three core passes imply 24, 36, and 48 visits. Each choice needs a matching state allocation and graph identity. Changing the pass count must invalidate incompatible cached sessions or graphs.

The reviewed #32694 mechanism accepts the metadata and a configured pass count. It does not imply adaptive early stopping or a universal right to share KV between passes. Keep those as explicit experiments with their own numerical/quality evidence.

## 17. Coding quality and Qwen comparison

The reason to build the port is practical coding utility, not just successful token generation. The publisher's table reports strong repository-task results for Mini, while the compared Qwen 3.8 27B remains competitive and ahead on some tasks. For example, the reported DeepSWE values are 48.2 versus 42.2, while Terminal Bench v2.1 is 71.6 versus 73.0. These are reported evaluation results with stated harness conditions; they do not establish the quality of a new compact local artifact. [S19]

The Hugging Face demos are useful prompts for exploratory testing but are not a general maintainability benchmark. Include their broad task types—UI generation, code iteration, visual feedback only after vision support—in an evaluation plan without treating an attractive screenshot as sufficient correctness evidence.

### 17.1 Evaluate the port and the model separately

Use two comparisons:

1. **Port fidelity:** released Mini reference versus GEM 16 Mini under the closest matched numerical conditions, then reference/native versus compact Mini. This isolates engine and quantization effects.
2. **Product usefulness:** the qualified compact Mini system versus the user's selected Qwen 3.8 27B setup under matched tool access, prompts, and resource budgets. This answers which local coding system is more useful.

A win in the second comparison cannot excuse a broken numerical implementation. A small logit error in the first comparison does not automatically predict coding quality.

### 17.2 Proposed task set

Build a development set and a separate frozen release set covering:

- Bug fixes in small C++ and Python repositories with executable tests.
- Refactoring under explicit API and behavior constraints.
- CMake/build failures and dependency mistakes.
- CUDA kernels with correctness checks before performance measurement.
- Structured tool calls and multi-step edit/test cycles.
- Edge cases involving long files and cross-file context.
- German-language requests for English code/comments where relevant to the user.
- Small web/UI tasks with interaction tests, not only screenshots.

Measure task completion, tests passed, regressions, unnecessary changes, error handling, adherence to repository conventions, code clarity, number of tool turns, wall-clock completion time, and generated-token cost. Use blinded human review for maintainability on a representative subset.

Freeze prompts, repository revisions, tool harness, context/output limits, and sampling settings. Report native/reference and compact precision separately. Set acceptable quality loss before choosing the winning quantization profile, rather than redefining success after seeing results.

Do not relabel a single successful generation as proof of a general coding-quality advantage. The final deployment decision should weigh memory, latency, tool reliability, and the user's actual repositories together.

## 18. Risks, open questions, and decision checkpoints

### 18.1 Risk register

| Risk | Likely symptom | Early detection | Response |
| --- | --- | --- | --- |
| Wrong loop reset/bank | Fluent but degraded output; divergence grows on later passes | Intermediate captures and multi-block fixture | Fix residual state before quantization work |
| Shared pass-specific temporal state | Prefill/decode mismatch; context-dependent corruption | Per-visit sentinels and state tests | Separate all KV/conv owners |
| Missing native outer scale | Load failure or large expert-output error | Non-unit scale fixture and full tensor accounting | Correct importer, loader, and graph binding together |
| Wrong native rounding/activation order | Small local errors, unstable routing or later divergence | Precision-matched intermediate comparison | Reproduce the declared native contract |
| Quantizing sensitive controllers too early | Disproportionate quality loss for small memory savings | Protected-versus-compressed ablation | Keep control tensors conservative |
| Compact experts lose coding quality | Task success falls despite reasonable prose | Frozen code/tool evaluation | Adjust rate allocation or choose a larger-memory profile |
| Prefill exceeds memory | Loads successfully, fails on a long prompt | Full peak-allocation trace | Bound chunk size and attention intermediates |
| Physical/logical placement confused | Unexpected CPU execution or transfers | Inspect each physical tensor and visit state device | Use explicit placement records |
| Gemma regression | Existing profile changes behavior or fails to load | Existing relevant regression tests | Keep model contracts and schemas separate |
| Protocol mismatch | Bad tool calls, incorrect stopping, excessive markers | Exact template and streaming tests | Add dedicated renderer/parser |
| Upstream changes during work | Inconsistent conversion/runtime schemas | Pinned revisions and manifest checks | Review a deliberate reference update |
| Optional feature contaminates MVP | More state paths and unqualified memory use | Capability gates | Release text first, qualify extensions separately |

### 18.2 Open questions to answer with implementation evidence

1. Which compact expert representation reaches the proposed weight budget with acceptable coding quality?
2. Can existing GEM 16 Trellis kernels support the exact Inkling dimensions efficiently, or do they require new specializations?
3. How much native activation-quantization behavior is needed to match the intended reference envelope on the target GPU?
4. What is the real peak workspace during chunked prefill, relative-bias construction, and graph capture?
5. Which cache precision and context profile give the best quality/latency/memory balance?
6. Does DSpark improve wall-clock performance enough to justify its memory and rollback complexity?
7. Which forms of prefix reuse and session persistence are required by the intended coding-agent workflow?
8. Does the existing low-level tokenizer support Inkling's exact tokenizer pipeline, or is a new implementation/adaptor needed?

These are unresolved engineering questions, not reasons to delay the source contract, fixtures, importer, or correct reference operators.

### 18.3 Decision checkpoints

| Checkpoint | Continue when | Rework when |
| --- | --- | --- |
| Architecture | Tiny independent loop fixture and schedule invariants pass | Reset, bank, or state ownership remains ambiguous |
| Import | All scales/layouts decode correctly | Tensor bytes load but represented values differ |
| Reference inference | Real-checkpoint prefill/decode agrees within the declared precision envelope | Only free-running text appears plausible |
| Compact artifact | Fits the weight allocation and passes fidelity/quality checks | Memory fits only after unqualified semantic changes |
| 16 GiB deployment | Complete workload peaks retain reserve | Only loading or short decode fits |
| Product release | Coding/tool workflow and Gemma regressions pass | Protocol or state behavior remains inconsistent |

### 18.4 Scope and effort expectation

This is a new architecture backend with substantial reusable infrastructure. The loop graph itself is compact; the larger work is correct attention/shortconv/MoE behavior, native scales and quantization, state management, and qualification. Plan milestone by milestone. A reliable schedule estimate should follow WP0–WP2, when reference availability, tensor inventory, and reusable kernel coverage are known.

The recommended primary reference remains #32694. The strongest contribution to bring over from #32695 is its richer loop test topology and the storage-preserving NVFP4 packing concept, after correcting scale plumbing. Neither PR should be transplanted wholesale into GEM 16.

## 19. Suggested first implementation batch

1. Inspect the current working tree. Preserve the ongoing SenseNova work. Start an isolated host-only contract/inspector under the proposed `engines/inkling/` boundary. Re-read the pinned config, index and Safetensors header with strict size/offset/shape/scale checks.
2. Emit 48 chronological visits and assert 24 unique weight owners, three core passes, 40 local/8 global visits, and distinct KV and convolution slots. Test the mapping with a three-pass, multi-block fixture. Include snapshot restore and previous-pass bank selection.
3. Print single-request memory plans for uniform K3 at 65,536, 131,072, 200,000 and higher requested capacities, with separate FP8/INT8 K/V codes and scales. Report both source-precision and 8-bit dense-weight budgets, including row scales, expert sidecars, alignment, independent embedding/head and bounded workspaces. Cross-check the pure payload against Section 11 before a full conversion.
4. Verify source dequantization with non-unit outer scales, interleaved gate/up sentinels, and samples from NVFP4 layer 0 and MXFP8 layer 20. Use the existing [K3/K4 tile codec](tools/gem16_compile/trellis35_quant.py) and [Gemma format specification](tools/gem16_compile/specs/trellis35-experts-v1.json) as references. The Gemma spec mandates a 64/64 expert split and 2,816/704 geometry. Inkling needs 2,304/1,152 and an independent fixed-rate manifest. In the [CUDA interface](src/cuda/trellis35/reference.h), `T3` names a three-row execution kernel. Weight rate is the codec's K3 parameter.
5. Next, run one real expert through source reconstruction, K3 encode/decode and the Inkling projection/activation against independent outputs. For model calibration include activations from all three core passes. Pair this with deterministic tokenizer and first-prefill/first-decode fixtures from the pinned oracle before full-artifact generation.

**First mergeable result:** host inspector, exact tensor-family byte counts, schedule tests and the K3 memory worksheet covering the 64K minimum and the 200K-plus stretch target. The standalone runner, shared product dispatch, full-checkpoint conversion and GPU qualification follow those checks. Under the repository evidence policy, report routine checks with the change and keep development measurements in the ignored results directory.

## 20. Source register

References below are primary model, implementation, repository, or release sources. Pinned source links support code-level findings; live model-host API links support the observed inventory. Review the recorded revisions before refreshing any source.

### Model and release sources

- **S1 — Model configuration:** [Inkling 2 Mini config at the observed checkpoint revision][S1]. Architecture dimensions, loop settings, vision/draft configuration, attention and MoE constants.
- **S2 — Hugging Face launch article:** [Welcome Inkling 2 Mini][S2], with [pinned article source](https://github.com/huggingface/blog/blob/af9903ce63a870143c21eae710acbd7cc9f8a2c5/inkling2mini.md). Ecosystem guidance and demos; not a GEM 16 benchmark.
- **S3 — Official GGUF inventory:** [ggml-org repository at the observed revision][S3], with [file-size API](https://huggingface.co/api/models/ggml-org/Inkling-2-Mini-GGUF?blobs=true).
- **S19 — Publisher model card:** [README at the observed checkpoint revision][S19]. Parameter accounting and reported benchmark results.
- **S26 — Original checkpoint inventory:** [original repository at the observed revision][S26], [safetensors index](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/6e7c8248f75265bdd4fbab5273304243b5d8c2cb/model.safetensors.index.json).
- **S27 — Chat protocol:** [original chat template][S27], [tokenizer configuration](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/6e7c8248f75265bdd4fbab5273304243b5d8c2cb/tokenizer_config.json), [generation configuration](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/6e7c8248f75265bdd4fbab5273304243b5d8c2cb/generation_config.json).
- **S29 — Native precision contract:** [hf_quant_config.json][S29]. Tensor-family dtypes, activation formats, scale-selection requirements, and declared weight-transform metadata.

### llama.cpp reviews and implementation

- **S4 — PR #32694:** [discussion and status][S4], including [CISC approval](https://github.com/ggml-org/llama.cpp/pull/32694#pullrequestreview-5999255129).
- **S5 — PR #32695:** [discussion and status][S5].
- **S6 — #32694 head checks:** [check-runs API][S6].
- **S7 — #32695 head checks:** [check-runs API][S7].
- **S8 — #32694 loop graph:** [inkling2-loop.cpp][S8], plus [base Inkling graph](https://github.com/pcuenca/llama.cpp/blob/d7cb78c913ca76062302e8ffb5996ba3a946e41b/src/models/inkling2.cpp).
- **S9 — #32695 converter:** [conversion/inkling2.py][S9]. Native packing at approximately lines 69–89, native expert branch around 206–218, emitted scales around 339–347.
- **S12 — #32694 converter:** [conversion/inkling2.py][S12]. Loop validation, tensor mapping, query packing, and precision policy.
- **S13 — #32695 shared loader:** [llama-model.cpp][S13]. Device placement around 1825–1850, optional expert scales around 1926–1935, aliases around 2023–2028, tensor allocation around 2569.
- **S14 — #32694 quantizer:** [llama-quant.cpp][S14], especially loop exclusions around 343–350. Compare [#32695 quantizer](https://github.com/danielhanchen/llama.cpp/blob/6196d9802e0757a5218f16f91d9a6830793ba800/src/llama-quant.cpp).
- **S15 — Architecture tests:** [#32694 tests][S15] and [#32695 tests](https://github.com/danielhanchen/llama.cpp/blob/6196d9802e0757a5218f16f91d9a6830793ba800/tests/test-llama-archs.cpp).
- **S16 — #32695 graph call and scale behavior:** [Inkling graph][S16], [graph declaration](https://github.com/danielhanchen/llama.cpp/blob/6196d9802e0757a5218f16f91d9a6830793ba800/src/llama-graph.h), [graph implementation](https://github.com/danielhanchen/llama.cpp/blob/6196d9802e0757a5218f16f91d9a6830793ba800/src/llama-graph.cpp), [complete-tensor check](https://github.com/danielhanchen/llama.cpp/blob/6196d9802e0757a5218f16f91d9a6830793ba800/src/llama-model-loader.cpp).
- **S17 — #32694 shared loader:** [llama-model.cpp][S17]. Placement around 1807–1829, optional scales after 1853, tensor device selection around 2548.
- **Additional format/lifecycle references:** [#32694 save support switch](https://github.com/pcuenca/llama.cpp/blob/d7cb78c913ca76062302e8ffb5996ba3a946e41b/src/llama-arch.cpp), [#32695 loop helpers](https://github.com/danielhanchen/llama.cpp/blob/6196d9802e0757a5218f16f91d9a6830793ba800/src/llama-hparams.cpp), [#32695 saver](https://github.com/danielhanchen/llama.cpp/blob/6196d9802e0757a5218f16f91d9a6830793ba800/src/llama-model-saver.cpp).

### GEM 16 sources

- **S10 — Existing contract:** [config.cpp][S10] and [README](https://github.com/Danmoreng/gem16/blob/9952a5586eff94d26af5c8c642c6fd5b38ad22a6/README.md).
- **S11 — Existing attention/state planner:** [gemma4_26b_attention.cpp][S11], [creation/allocation path](https://github.com/Danmoreng/gem16/blob/9952a5586eff94d26af5c8c642c6fd5b38ad22a6/src/cuda/engine/detail/gemma4_26b_create.inc), [compile-time constants](https://github.com/Danmoreng/gem16/blob/9952a5586eff94d26af5c8c642c6fd5b38ad22a6/src/cuda/engine/detail/gemma4_26b_common.inc).
- **S20 — Variant/tokenizer handling:** [model_variant.cpp][S20], [tokenizer_config.cpp](https://github.com/Danmoreng/gem16/blob/9952a5586eff94d26af5c8c642c6fd5b38ad22a6/src/model/tokenizer_config.cpp), [tokenizer.cpp](https://github.com/Danmoreng/gem16/blob/9952a5586eff94d26af5c8c642c6fd5b38ad22a6/src/model/tokenizer.cpp).
- **S21 — Compiler and packed formats:** [profiles.py][S21], [native_nvfp4.py](https://github.com/Danmoreng/gem16/blob/9952a5586eff94d26af5c8c642c6fd5b38ad22a6/tools/gem16_compile/native_nvfp4.py), [Trellis35 spec](https://github.com/Danmoreng/gem16/blob/9952a5586eff94d26af5c8c642c6fd5b38ad22a6/tools/gem16_compile/specs/trellis35-experts-v1.json), [compiled loader](https://github.com/Danmoreng/gem16/blob/9952a5586eff94d26af5c8c642c6fd5b38ad22a6/src/model/gemma4_26b_compiled_loader.cpp).
- **Additional runtime references:** [MoE reference](https://github.com/Danmoreng/gem16/blob/9952a5586eff94d26af5c8c642c6fd5b38ad22a6/src/cuda/moe/reference.cu), [target model loading](https://github.com/Danmoreng/gem16/blob/9952a5586eff94d26af5c8c642c6fd5b38ad22a6/src/cuda/engine/target_model.cu), [chat runtime](https://github.com/Danmoreng/gem16/blob/9952a5586eff94d26af5c8c642c6fd5b38ad22a6/src/runtime/chat.cpp), [OpenAI-compatible chat server](https://github.com/Danmoreng/gem16/blob/9952a5586eff94d26af5c8c642c6fd5b38ad22a6/src/server/openai_chat.cpp).

### Independent numerical reference

- **S18 — Optimized loop controller numerics:** [SGLang controller kernels][S18], plus [controller definitions and query packing](https://github.com/sgl-project/sglang/blob/92e894ef904bfdb5c0cf2f2a541cbd4eec023573/python/sglang/srt/models/inkling_common/inkling2_loop.py).
- **S22 — Model/residual/loop execution:** [SGLang model][S22], [residual-attention implementation](https://github.com/sgl-project/sglang/blob/92e894ef904bfdb5c0cf2f2a541cbd4eec023573/python/sglang/srt/models/inkling_common/inkling2_attn_res.py), [configuration and state-slot mapping](https://github.com/sgl-project/sglang/blob/92e894ef904bfdb5c0cf2f2a541cbd4eec023573/python/sglang/srt/configs/inkling2.py).
- **S23 — Attention:** [SGLang Inkling attention][S23].
- **S24 — Short convolution:** [SGLang Inkling shortconv][S24].
- **S25 — Expert behavior:** [SGLang Inkling MoE][S25], with [stable routing kernel](https://github.com/sgl-project/sglang/blob/92e894ef904bfdb5c0cf2f2a541cbd4eec023573/python/sglang/kernels/ops/moe/inkling2_route.py).
- **S28 — Vision configuration and behavior entry points:** [model configuration][S28] and the [SGLang model source][S22]; resolve and pin the processor/vision operator sources when starting the vision milestone.

### Review limits

This plan is based on actual source and metadata inspection, independent reviewer cross-checks, and explicit memory arithmetic. A small synthetic packing check during the review verified that #32695's NVFP4 row repacking preserved the tested nibbles and block-scale bytes for widths 64, 128, 1,152, and 2,304. That check did not validate the full importer or runtime scale application. No llama.cpp build, full checkpoint load, GEM 16 port, GPU benchmark, or task-quality experiment was performed here. The work packages and release gates specify how to establish those missing results.

[S1]: https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/6e7c8248f75265bdd4fbab5273304243b5d8c2cb/config.json
[S2]: https://huggingface.co/blog/inkling2mini#llama-app-and-llamacpp
[S3]: https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/tree/db61c5b492a6a034d986328d28274af0a439aa6c
[S4]: https://github.com/ggml-org/llama.cpp/pull/32694
[S5]: https://github.com/ggml-org/llama.cpp/pull/32695
[S6]: https://api.github.com/repos/ggml-org/llama.cpp/commits/d7cb78c913ca76062302e8ffb5996ba3a946e41b/check-runs
[S7]: https://api.github.com/repos/ggml-org/llama.cpp/commits/6196d9802e0757a5218f16f91d9a6830793ba800/check-runs
[S8]: https://github.com/pcuenca/llama.cpp/blob/d7cb78c913ca76062302e8ffb5996ba3a946e41b/src/models/inkling2-loop.cpp
[S9]: https://github.com/danielhanchen/llama.cpp/blob/6196d9802e0757a5218f16f91d9a6830793ba800/conversion/inkling2.py
[S10]: https://github.com/Danmoreng/gem16/blob/9952a5586eff94d26af5c8c642c6fd5b38ad22a6/src/model/config.cpp
[S11]: https://github.com/Danmoreng/gem16/blob/9952a5586eff94d26af5c8c642c6fd5b38ad22a6/src/model/gemma4_26b_attention.cpp
[S12]: https://github.com/pcuenca/llama.cpp/blob/d7cb78c913ca76062302e8ffb5996ba3a946e41b/conversion/inkling2.py
[S13]: https://github.com/danielhanchen/llama.cpp/blob/6196d9802e0757a5218f16f91d9a6830793ba800/src/llama-model.cpp
[S14]: https://github.com/pcuenca/llama.cpp/blob/d7cb78c913ca76062302e8ffb5996ba3a946e41b/src/llama-quant.cpp
[S15]: https://github.com/pcuenca/llama.cpp/blob/d7cb78c913ca76062302e8ffb5996ba3a946e41b/tests/test-llama-archs.cpp
[S16]: https://github.com/danielhanchen/llama.cpp/blob/6196d9802e0757a5218f16f91d9a6830793ba800/src/models/inkling2.cpp
[S17]: https://github.com/pcuenca/llama.cpp/blob/d7cb78c913ca76062302e8ffb5996ba3a946e41b/src/llama-model.cpp
[S18]: https://github.com/sgl-project/sglang/blob/92e894ef904bfdb5c0cf2f2a541cbd4eec023573/python/sglang/kernels/ops/elementwise/inkling2_loop.py
[S19]: https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/6e7c8248f75265bdd4fbab5273304243b5d8c2cb/README.md
[S20]: https://github.com/Danmoreng/gem16/blob/9952a5586eff94d26af5c8c642c6fd5b38ad22a6/src/model/model_variant.cpp
[S21]: https://github.com/Danmoreng/gem16/blob/9952a5586eff94d26af5c8c642c6fd5b38ad22a6/tools/gem16_compile/profiles.py
[S22]: https://github.com/sgl-project/sglang/blob/92e894ef904bfdb5c0cf2f2a541cbd4eec023573/python/sglang/srt/models/inkling2.py
[S23]: https://github.com/sgl-project/sglang/blob/92e894ef904bfdb5c0cf2f2a541cbd4eec023573/python/sglang/srt/models/inkling_common/inkling2_attn.py
[S24]: https://github.com/sgl-project/sglang/blob/92e894ef904bfdb5c0cf2f2a541cbd4eec023573/python/sglang/srt/models/inkling_common/inkling2_sconv.py
[S25]: https://github.com/sgl-project/sglang/blob/92e894ef904bfdb5c0cf2f2a541cbd4eec023573/python/sglang/srt/models/inkling_common/inkling2_moe.py
[S26]: https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/6e7c8248f75265bdd4fbab5273304243b5d8c2cb
[S27]: https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/6e7c8248f75265bdd4fbab5273304243b5d8c2cb/chat_template.jinja
[S28]: https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/6e7c8248f75265bdd4fbab5273304243b5d8c2cb/config.json
[S29]: https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/6e7c8248f75265bdd4fbab5273304243b5d8c2cb/hf_quant_config.json
