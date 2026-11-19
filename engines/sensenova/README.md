# SenseNova Loop 9B Preview on SM120

This experimental, single-request C++20/CUDA text engine loads the calibrated ModelOpt W4A4
checkpoint at [gitcommit90 revision 8edc128](https://huggingface.co/gitcommit90/SenseNova-Loop-9B-Preview-NVFP4/tree/8edc128b0e751107315c77a58ed73caad5c41d45).
It requires Linux, an SM120 GPU, CUDA with SM120a compilation support, OpenSSL and CMake.
Its standalone CMake build reuses Gem16's Safetensors reader, NVFP4 kernels and pinned CUTLASS
submodule. The text frontend expects the pinned model, tokenizer and template under
`models/checkpoints/sensenova-loop-9b-preview-nvfp4-8edc128/`. Run these commands from the
SenseNova branch checkout.

```sh
git submodule update --init third_party/cutlass
cmake -S engines/sensenova -B build/sensenova -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/sensenova --target sensenova-run
third_party/cache/unsloth-nvfp4-env/bin/python engines/sensenova/run.py \
  'Antworte nur mit der Zahl. Was ist 17 plus 25?' --max-new-tokens 20
```

The generation default is **W4A4 CUTLASS prefill with 2,048-row chunks and fused BF16 attention,
followed by W4A8 decode with split-KV attention**. MTP is opt-in. The runner prints the selected
projection and attention paths at startup.

Supplying any explicit precision, chunk or kernel option selects the existing low-level
configuration with its original defaults. `--precision w4a8` selects the previous W4A8 reference
profile. `--precision w4a4` selects direct W4A4 for both phases, using the ModelOpt activation
format. In the hybrid profile both phases read one resident copy of the same checkpoint weights.
W4A8 uses E4M3 activations, retaining the calibrated global activation scale and a dynamic E4M3 block
scale per 16 input values. It maps the calibrated block range onto the E4M3 maximum of 448.
The default mixed E2M1 × E4M3 SM120 matrix instruction computes the partial dot products, and
the kernel applies the original weight block scales and accumulates in FP32. The kernel expands the packed E2M1 nibbles into the
register layout specified by the [NVIDIA PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma).

The text frontend uses Python with tokenizers and Jinja2 to apply the pinned chat template.
It selects greedy decoding and thinking off. Use `--thinking` for the reasoning template.
The native executable accepts `[--precision w4a4|w4a8] [--prefill-chunk N] [--prefill-attention MODE] [--prefill-projection MODE] [--decode-attention MODE] [--decode-precision w4a8] [--mtp-draft-tokens N] [--mtp-text-lookup] [--fixed-output-benchmark] model.safetensors max_new_tokens token_id [...]`.
The session supports up to 17,519 total tokens. The benchmark option masks both EOS IDs and reports progress
at chunk boundaries coinciding with multiples of 2,048 prompt tokens. The checkpoint includes vision and MTP weights.

In the explicit configuration, W4A8 defaults to **1,024 prompt positions per layer visit**
and W4A4 defaults to one.
Use `--prefill-chunk N` to select a logical chunk size from 1 through 8,192 for either precision.
The final chunk can have any length. Each Gated
DeltaNet visit batches the causal convolution and stages eight Q/K vectors at a time for the chronological FP32 state update.
The reference attention kernel processes at most 64 query rows at a time against all visible KV positions. At the maximum session capacity this bounds
the temporary FP32 score buffer to 68.44 MiB. Decode and explicit `--prefill-chunk 1` use the
single-token path.

The prefill offers the following explicit kernel choices.

| Option | Arithmetic and memory |
|---|---|
| `--prefill-attention reference` (explicit configuration default) | Uses the scalar path's FP32 reduction order and a bounded score buffer. |
| `--prefill-attention fused` | Uses the vendored CUTLASS causal attention kernel, grouped by KV head. It applies online softmax with FP32 statistics and BF16 Tensor Core operands. A 1,024-row chunk uses 16 MiB for partial outputs, plus the score row used by decode. |
| `--prefill-projection mixed` (explicit configuration default) | Uses native E2M1 × E4M3 MMA for W4A8 and the direct SM120 projection for W4A4. |
| `--prefill-projection scaled-fp16` | Folds the block scales into exactly representable FP16 operands and uses FP32 MMA accumulators. |
| `--prefill-projection partial-fp16` | Uses the same W4 and rounded E4M3 values. Each warp sums 32 products with FP16 MMA and promotes the partial sum to FP32. |
| `--precision w4a4 --prefill-projection cutlass-fp4` | Uses SM120 block-scaled E2M1 × E2M1 CUTLASS. The loader binds one resident row-major copy of each weight and interleaves its scale bytes. |

Both FP16 projection modes require W4A8 and a chunk above one. They expand weights in registers or
thread-block shared memory and reserve activation scratch during setup. W4A4 uses the direct SM120
kernel with the default projection option. The CUTLASS mode packs activations using the same
W4A4 quantization and writes the scale interleave directly. Fused attention is available in either
precision with chunks above one. Fused attention and different projection kernels can change rounding
and greedy output.

## Decode and speculative generation

`--decode-attention reference` is the default for explicit configurations. `--decode-attention split-kv` selects experimental
single-row grouped BF16-KV attention with FP32 tile partials and a stable merge. Both modes are
available through the text and Wikipedia frontends. The split changes the FP32 reduction order and
can change generated IDs. Prefill uses its configured arithmetic, including single-row prompt tails.

With `--precision w4a4 --prefill-projection cutlass-fp4`, the explicit option
`--decode-precision w4a8` switches generated-token steps and verification to W4A8. Prefill,
including single-row tails, continues to use native W4A4. Both paths read the same resident
weight bytes and scales. This hybrid arithmetic can change generated IDs.

`--mtp-draft-tokens 0` selects ordinary decode. Values `1`, `2` and `3` select fixed-depth experimental
speculation with W4A8 decode and the checkpoint's BF16 draft layer. The draft uses separate K/V and shares the
resident Target embedding and full vocabulary head. During priming, position `p` pairs the Target's
post-norm hidden at `p` with the known ID at `p + 1`. The first generated ID supplies the last such pair.
The pairing follows the [pinned target forward](https://huggingface.co/gitcommit90/SenseNova-Loop-9B-Preview-NVFP4/blob/8edc128b0e751107315c77a58ed73caad5c41d45/runtime/overlay/python/sglang/srt/models/sensenova_loop.py),
[SGLang scheduler](https://github.com/sgl-project/sglang/blob/336c54ac1e721197806d94b6929f567446a59693/python/sglang/srt/speculative/eagle_worker_v2.py)
and [BF16 draft forward](https://github.com/sgl-project/sglang/blob/336c54ac1e721197806d94b6929f567446a59693/python/sglang/srt/models/qwen3_5_mtp.py).

Target verification uses causal rows of the same sequence with regular mixed W4A8 projections and the
selected decode attention. Adjacent projections share the quantized input when they take the same
rows and use identical W4A8 calibration. The hybrid path loads aligned weight stripes and scales
from the resident row-major layout. With split-KV, the verifier groups short-context launches and
shares the KV tile across four verify rows at 16K and above. The draft and verifier select top-1
from BF16-rounded logits with a segmented reduction and preserve the lower-ID tie rule.
A complete acceptance swaps in the tentative FP32 GDN state. A partial
acceptance replays only the committed GDN transitions and updates convolution history from recorded
pre-convolution values. Rejected K/V rows are overwritten before reuse. Both EOS IDs and the output
budget apply to each generated ID. Short tails use ordinary decode.

The fixed-depth neural chain feeds proposal IDs directly to the next draft step on the GPU.
The host reads the proposal group before target verification. If a draft EOS occurs, only
the prefix through that EOS reaches the target. The runner counts any later draft steps
discarded in that group.

With D2 or D3, `--mtp-text-lookup` selects an experimental alternative for repeated text.
It makes one BF16 neural proposal, then looks for a four-ID suffix match in the last 4,096
processed prompt and output IDs. Any extra proposals go through the same target verifier
and shifted draft-KV repair. The runner reports proposed and accepted lookup IDs.

The runner reports the configured depth, reserved rows and GPU arena bytes at startup, and reports
accepted prefixes, verify rows and time spent in priming, drafting, verification and commit at exit.
Compare MTP with ordinary decode using the same prefill and decode modes.

The native loader validates the complete file hash and the text tensor shapes before using
each tensor. The 200 packed text matrices and block scales undergo a byte-preserving layout
change at load. ModelOpt global multipliers are converted to the divisor convention of the
Gem16 SM120 matrix kernels. Each of the 56 execution slots owns its own BF16 KV cache or
FP32 recurrent state and convolution history. Both visits share one device copy of a
physical layer's parameters. Routing uses FP32 and 20 Sinkhorn iterations. All recurring
buffers have fixed capacity. The Python frontend and model-repository code are outside
the native inference path.

## Wikipedia benchmark

Run the same article and German instruction as the Gemma benchmark with the SenseNova chat template.
The workload uses 16,384 native input IDs, 1,135 greedy output IDs, an empty initial cache and thinking off.
The executable reports model time from the start of prefill through the first ID, followed by 1,134 decode intervals.
The prompt preparation uses the pinned local Gemma tokenizer to recover the article text.

```sh
third_party/cache/unsloth-nvfp4-env/bin/python engines/sensenova/benchmark_wikipedia.py \
  --precision w4a8 --prefill-chunk 1024 --prefill-attention fused --prefill-projection partial-fp16 \
  --decode-attention split-kv --mtp-draft-tokens 1
```

For the batched native W4A4 experiment, use the same benchmark with these options.

```sh
third_party/cache/unsloth-nvfp4-env/bin/python engines/sensenova/benchmark_wikipedia.py \
  --precision w4a4 --prefill-chunk 2048 --prefill-attention fused \
  --prefill-projection cutlass-fp4 --decode-attention split-kv
```

Run the benchmark without arithmetic flags for the default hybrid path. Add
`--mtp-draft-tokens 1` to enable D1 on that path.

## Numerical checks

Build `sensenova-validation` for the test-only executable. Use the same Python environment
as above for the checks. `test_projections.py --precision w4a4` compares all 200 matrices on identical inputs
against the installed vLLM CUTLASS operator. `compare_logits.py --precision w4a4 'The capital of France is
Paris. What is the capital of Italy?'` compares three teacher-forced full-vocabulary outputs
against a batched PyTorch implementation that unpacks and emulates NVFP4. At initial bring-up
the isolated projections passed and the accumulated full-model differences exceeded the
cosine threshold at one of these positions. Treat generation and timings as prototype results.

Run `build/sensenova/sensenova-validation models/checkpoints/sensenova-loop-9b-preview-nvfp4-8edc128/model.safetensors --check-prefill`
to compare full-vocabulary logits, all live KV entries, convolution histories and FP32 recurrent states against
single-token scheduling over full and partial chunks and subsequent decode steps.

Use `test_projections.py --precision w4a8` for the source-order FP32 projection oracle
with E4M3-rounded inputs. `compare_logits.py` accepts the same precision option. The
test executable's `--sequence` option returns all positions for a sequence of up to 64
token IDs, so paired comparisons can use the same token history in both modes.

Use `sensenova-validation --check-fused-attention` to test grouped query heads, nonzero cache offsets,
partial tiles, the maximum context boundary and causal masking against scalar attention.
`sensenova-validation --check-decode-attention` checks the split-KV alternatives against scalar attention
and verifies future-row masking up to the full context. `--bench-decode-attention` measures the tile
sizes separately using CUDA events. Build and run `sensenova-mtp-schedule-test` for the host EOS and
budget tests. `--check-verify-attention` compares grouped verification with single rows at
tile and context boundaries. `--check-head-selection` checks BF16 ties and EOS handling at
every verify width. `sensenova-validation [--decode-attention MODE] model.safetensors --check-verify` tests
both the checkpoint-based serial verifier and the batched GDN replay path against ordinary decode,
including every rejection position for D1–D3, all provisional logits and committed Target/Draft state.
With the same model path, `--check-draft-priming` compares one-shot and unevenly chunked draft priming.
Redirect `--draft-trace` output to a scratch file and pass it and the model path to `draft_oracle.py`
to compare the native forwards with the offline CPU BF16 oracle.
Use `sensenova-validation --prefill-projection MODE model.safetensors --check-prefill-projections` with
`scaled-fp16` or `partial-fp16` to compare every packed projection against mixed W4A8 on identical inputs.
`sensenova-validation --precision w4a4 --prefill-projection cutlass-fp4 model.safetensors --check-prefill-projections`
compares E2M1 bytes, E4M3 scales and BF16 outputs with the direct W4A4 path on all 200 matrices.
Use the same W4A4 options with `--check-prefill` to test chunking and the transition to single-row decode.
Adding `--decode-precision w4a8` compares the two weight layouts over one to four W4A8 rows for
`--check-prefill-projections`. Use the hybrid options with `--check-verify` for the full state comparison.
`compare_logits.py` also accepts the two prefill options for comparison with the independent PyTorch oracle.
