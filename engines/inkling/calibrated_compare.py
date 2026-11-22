"""Calibrate complete K3 MoE layers and replay held-out teacher-forced sequences.

From the repo root run python -m engines.inkling.calibrated_compare MODEL BIN_DIR OUTPUT
with Transformers 5.24.0 and the CUDA-capable PyTorch reference environment.
"""

import argparse
from collections import defaultdict
from contextlib import contextmanager
from importlib.metadata import version
import hashlib
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
import torch
import transformers

from engines.inkling.checkpoint import Checkpoint
from engines.inkling.reference_experts import load_teacher
from tools.experiment_scratch import experiment_scratch
from tools.gem16_compile.trellis35 import finalize_hessian, regularize_weight
from tools.gem16_compile.trellis35_artifact import NativeTools, decode_payload_matrix, sha256_file
from tools.gem16_compile.trellis35_quant import reconstruct_matrix

ROOT = Path(__file__).resolve().parents[2]
LAYERS = (6, 20)
FAMILIES = ("gate_up", "down")
CALIBRATION = (
    "src/model/safetensors.cpp", "src/model/config.cpp", "src/model/tokenizer.cpp",
    "tools/fetch_model.py", "tools/compare_manifests.py", "docs/ARCHITECTURE.md",
    "docs/PRODUCT_CONTRACT.md", "docs/CORRECTNESS.md",
)
HOLDOUT = (
    "tests/unit/sampling_test.cpp", "tests/unit/image_test.cpp", "src/model/audio.cpp",
    "tools/experiment_scratch.py", "tools/inventory_safetensors.py",
    "docs/AGENT_COMPATIBILITY.md", "docs/BENCHMARKING.md", "docs/DEVELOPMENT.md",
)


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def corpus(tokenizer, files, windows, length):
    samples = []
    for name in files:
        source = (ROOT / name).read_bytes()
        ids = tokenizer.encode(source.decode(), add_special_tokens=False).ids
        if len(ids) < windows * length:
            raise ValueError(f"insufficient disjoint token windows in {name}: {len(ids)}")
        for start in np.linspace(0, len(ids) - length, windows, dtype=int):
            samples.append(dict(file=name, file_sha256=hashlib.sha256(source).hexdigest(),
                                start=int(start), ids=ids[start:start + length]))
    return samples


class Moments:
    """One routed activation covariance per physical layer and matrix family."""

    def __init__(self):
        self.sums = {}
        self.counts = {}
        for layer in LAYERS:
            self.counts[layer] = np.zeros((3 if layer == 6 else 1, 128), dtype=np.int64)
            for family, width in zip(FAMILIES, (2304, 1152)):
                self.sums[layer, family] = torch.zeros((width, width), device="cuda", dtype=torch.float64)

    def capture(self, layer, visit, expert, gate_input, down_input):
        self.counts[layer][visit, expert] += gate_input.shape[0]
        for family, data in zip(FAMILIES, (gate_input, down_input)):
            # Fast FP32 Gram on each routed group, widened for accumulation across visits.
            gram = data.T @ data
            self.sums[layer, family].add_(gram)


def forward_batch(model, rows, moments=None):
    for i, layer in enumerate(model.model.layers):
        layer.mlp.experts.visit = 0
        layer.mlp.experts.capture = moments.capture if moments is not None and i in LAYERS else None
    ids = torch.tensor([row["ids"] for row in rows], device="cuda")
    # Independent equal-length sequences, no padding, no stored KV. The graph computes all 48 visits.
    hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
    if any(layer.mlp.experts.visit != (3 if 6 <= i < 18 else 1)
           for i, layer in enumerate(model.model.layers)):
        raise RuntimeError("incomplete loop traversal")
    return hidden


def dense_override(ckpt, layer, family, expert, payload, sidecars):
    shape = (2304 if family == "gate_up" else 1152, 2304)
    decoded = decode_payload_matrix(payload, 3, *shape)
    restored = reconstruct_matrix(decoded, *sidecars).T.astype(np.float32)
    if family == "gate_up":
        restored = restored.reshape(2, 1152, 2304).transpose(1, 0, 2).reshape(2304, 2304)
    if layer < 20:
        factor = source_outer(ckpt, layer, family, expert)
        if factor:
            restored /= factor
        elif np.any(restored):
            raise ValueError("nonzero reconstruction of zero-scale expert")
    return torch.from_numpy(np.ascontiguousarray(restored)).bfloat16()


def compile_layers(ckpt, tools, moments, mode, destination):
    compiled = {}
    for layer in LAYERS:
        path = destination / mode / f"layer-{layer:02}"
        path.mkdir(parents=True)
        family_h = {}
        for family, width in zip(FAMILIES, (2304, 1152)):
            if mode == "calibrated":
                total = moments.sums[layer, family].cpu().numpy()
                rows = int(moments.counts[layer].sum())
            else:
                total, rows = np.eye(width), 1
            family_h[family] = finalize_hessian(total, rows, seed=0, domain=f"inkling-{layer}-{family}")
        # The current K3 execution control uses dense BF16 reconstructions, one expert at a time.
        shadow = ([], [])
        descriptors = []
        for expert in range(128):
            gate, up, down = ckpt.expert(layer, expert)
            for slot, (family, matrix) in enumerate(zip(FAMILIES, (np.concatenate((gate, up)).T, down.T))):
                h = family_h[family]
                domain = f"inkling-{layer}-{family}-{expert}"
                reg = regularize_weight(matrix, h.input_signs, seed=0, domain=domain)
                with experiment_scratch("inkling-calibrate", expected_gib=1) as scratch:
                    candidate = tools.compile_candidate(reg, h, 3, scratch / family)
                    prefix = f"expert-{expert:03}.{family}"
                    payload = candidate.payload_path.read_bytes()
                    source_scales = [np.fromfile(p, "<f2") for p in (candidate.suh_path, candidate.svh_path)]
                    dst = path / f"{prefix}.k3"
                    dst.write_bytes(payload)
                    for suffix, scale in zip(("suh", "svh"), source_scales):
                        scale.tofile(path / f"{prefix}.{suffix}.f16")
                shadow[slot].append(dense_override(ckpt, layer, family, expert, payload, source_scales))
                descriptors.append(dict(expert=expert, family=family, shape=list(matrix.shape), codes=dst.name,
                                        bytes=len(payload), sha256=candidate.payload_sha256,
                                        sidecar_sha256=[hashlib.sha256(x.tobytes()).hexdigest() for x in source_scales]))
            if expert % 16 == 15:
                print(f"{mode} layer {layer}: {expert + 1}/128", flush=True)
        write_json(path / "manifest.json", dict(source=ckpt.revision, rate=3, codebook=2, mode=mode,
                   orientation="input_output", gate_up="gate_then_up", scale_dtype="F16", experts=descriptors))
        compiled[layer] = shadow
    return compiled


def source_outer(ckpt, layer, family, expert):
    from safetensors import safe_open
    tag = "w13" if family == "gate_up" else "w2"
    name = f"model.llm.layers.{layer}.mlp.experts.{tag}_weight"
    with safe_open(ckpt.shard, framework="pt", device="cpu") as f:
        return (f.get_tensor(name + "_amax")[expert] / f.get_tensor(name + "_outer_scale_denominator")).item()


def source_shadows(ckpt):
    """Check the diagnostic dense GEMM boundary with the original weights in the two layers."""
    overrides = {}
    for layer in LAYERS:
        gate_rows, down_rows = [], []
        for e in range(128):
            gate, up, down = ckpt.expert(layer, e)
            matrices = (np.stack((gate, up), axis=1).reshape(2304, 2304), down)
            for family, matrix, rows in zip(FAMILIES, matrices, (gate_rows, down_rows)):
                if layer < 20:
                    scale = source_outer(ckpt, layer, family, e)
                    if scale:
                        matrix = matrix / scale
                rows.append(torch.from_numpy(matrix).bfloat16())
        overrides[layer] = (gate_rows, down_rows)
    return overrides


def score(ref, actual, labels):
    ref = ref.float().log_softmax(-1)
    actual = actual.float().log_softmax(-1)
    ref_top, trial_top = ref.argmax(-1), actual.argmax(-1)
    r = torch.arange(len(labels), device=labels.device)
    return dict(tokens=len(labels), same=int((ref_top == trial_top).sum()),
                ref_correct=int((ref_top == labels).sum()), correct=int((trial_top == labels).sum()),
                kl=float((ref.exp() * (ref - actual)).sum()),
                ref_nll=float(-ref[r, labels].sum()), nll=float(-actual[r, labels].sum()))


def capture_hidden(model, samples):
    return [row for i in range(0, len(samples), 4)
            for row in forward_batch(model, samples[i:i + 4]).cpu().unbind()]


def evaluate(model, holdout, reference_hidden, trial_hidden=None, reference_projection=None):
    rows = []
    for start in range(0, len(holdout), 4):
        samples = holdout[start:start + 4]
        hidden = (forward_batch(model, samples) if trial_hidden is None
                  else torch.stack(trial_hidden[start:start + len(samples)]).cuda())
        for i, sample in enumerate(samples):
            # Chunk the vocabulary projection to bound transient GPU memory.
            totals = defaultdict(float)
            for token in range(0, hidden.shape[1] - 1, 16):
                stop = min(token + 16, hidden.shape[1] - 1)
                project_ref = reference_projection if reference_projection is not None else model.lm_head
                ref = model.logit_softcap(project_ref(reference_hidden[start + i][token:stop].cuda()).float())
                trial = model.logit_softcap(model.lm_head(hidden[i, token:stop]).float())
                labels = torch.tensor(sample["ids"][token + 1:stop + 1], device="cuda")
                for k, v in score(ref, trial, labels).items():
                    totals[k] += v
            rows.append(dict(file=sample["file"], start=sample["start"], **totals))
    n = int(sum(r["tokens"] for r in rows))
    sums = {k:sum(r[k] for r in rows) for k in ("kl", "same", "ref_nll", "nll", "ref_correct", "correct")}
    return dict(tokens=n, same_top1=int(sums["same"]), mean_kl=sums["kl"]/n,
                reference_top1_correct=int(sums["ref_correct"]), candidate_top1_correct=int(sums["correct"]),
                reference_nll=sums["ref_nll"]/n, candidate_nll=sums["nll"]/n, windows=rows)


@contextmanager
def replace_layers(model, overrides):
    try:
        for i, tensors in overrides.items():
            model.model.layers[i].mlp.experts.override = tensors
        yield
    finally:
        for i in overrides:
            model.model.layers[i].mlp.experts.override = None


@torch.inference_mode()
def run(args):
    if transformers.__version__ != "5.24.0":
        raise ValueError("this reference requires Transformers 5.24.0")
    ckpt = Checkpoint(args.model)
    # The tokenizer is used only after checking it against the acquisition lock.
    lock = json.loads((ROOT / "models/inkling-2-mini-source.lock.json").read_text())
    tokenizer_path = args.model / "tokenizer.json"
    tokenizer_entry = next(f for f in lock["files"] if f["path"] == "tokenizer.json")
    if tokenizer_path.is_symlink() or sha256_file(tokenizer_path) != tokenizer_entry["sha256"]:
        raise ValueError("unexpected tokenizer")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    cal = corpus(tokenizer, CALIBRATION, 4, 192)
    hold = corpus(tokenizer, HOLDOUT, 2, 96)
    if {tuple(r["ids"]) for r in cal} & {tuple(r["ids"]) for r in hold}:
        raise ValueError("overlapping calibration/evaluation window")
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "input-ids.json", dict(calibration=cal, holdout=hold))
    torch.set_float32_matmul_precision("highest")
    model = load_teacher(ckpt)
    moments = Moments()
    for start in range(0, len(cal), 4):
        forward_batch(model, cal[start:start + 4], moments)
        print(f"calibrated source activations {start + 4}/{len(cal)} windows", flush=True)
    for layer in LAYERS:
        if not np.all(moments.counts[layer].sum(axis=1) == 8*len(cal)*len(cal[0]["ids"])):
            raise ValueError("calibration router observation count mismatch")
    reference = capture_hidden(model, hold)
    native = NativeTools(args.bin_dir / "gem16-trellis35-quantize", args.bin_dir / "gem16-trellis35-ldlq")
    report = dict(source=ckpt.revision, layers=LAYERS, physical_experts=256, calibration_tokens=6144,
                  calibration="routed, pooled per physical layer and projection; damping=0.025",
                  kv="stateless full-sequence teacher forcing", math="original NVFP4/MXFP8 block-scaled expert GEMMs; K3 BF16 reconstructed raw GEMM; identical source activation quantization",
                  input_sha256=sha256_file(args.output / "input-ids.json"), transformer_version=transformers.__version__,
                  torch_version=torch.__version__, cuda_version=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                  dependencies={p:version(p) for p in ("tokenizers", "safetensors", "huggingface-hub")},
                  encoder_sha256=sha256_file(native.quantize), ldlq_sha256=sha256_file(native.ldlq),
                  routes_by_visit={i:moments.counts[i].tolist() for i in LAYERS}, results={})
    write_json(args.output / "comparison.json", report)
    for mode in ("source_dense_control", "calibrated", "identity"):
        overrides = (source_shadows(ckpt) if mode == "source_dense_control"
                     else compile_layers(ckpt, native, moments, mode, args.output))
        with replace_layers(model, overrides):
            report["results"][mode] = evaluate(model, hold, reference)
        write_json(args.output / "comparison.json", report)
        print(mode, {k:v for k,v in report["results"][mode].items() if k != "windows"}, flush=True)
        if mode == "calibrated":
            for layer in LAYERS:
                with replace_layers(model, {layer: overrides[layer]}):
                    report["results"][f"calibrated_layer_{layer}"] = evaluate(model, hold, reference)
                write_json(args.output / "comparison.json", report)
        del overrides


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("bin_dir", type=Path)
    parser.add_argument("output", type=Path)
    run(parser.parse_args())
