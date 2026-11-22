"""Replay saved K3 layers against both native GEMMs and a matched dense source control."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
import transformers

from engines.inkling.calibrated_compare import (
    FAMILIES, LAYERS, capture_hidden, dense_override, evaluate, replace_layers,
    source_shadows, write_json,
)
from engines.inkling.checkpoint import Checkpoint
from engines.inkling.reference_experts import load_teacher
from tools.compare_manifests import load_json
from tools.gem16_compile.trellis35_artifact import CODEBOOK_ID, sha256_file


def checked_bytes(path, size, digest):
    if path.is_symlink() or not path.is_file() or path.stat().st_size != size:
        raise ValueError(f"unexpected artifact file: {path}")
    data = path.read_bytes()
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"unexpected artifact bytes: {path}")
    return data


def read_layers(ckpt, root, mode):
    overrides = {}
    for layer in LAYERS:
        path = root / mode / f"layer-{layer:02}"
        if path.resolve(strict=True) != path or (path / "manifest.json").is_symlink():
            raise ValueError("unexpected linked K3 artifact")
        manifest = load_json(path / "manifest.json", 1 << 20)
        expected = dict(source=ckpt.revision, rate=3, codebook=CODEBOOK_ID, mode=mode,
                        orientation="input_output", gate_up="gate_then_up", scale_dtype="F16")
        if any(manifest[k] != v for k, v in expected.items()) or len(manifest["experts"]) != 256:
            raise ValueError("unexpected K3 manifest")
        shadows = ([], [])
        for index, item in enumerate(manifest["experts"]):
            expert, slot = divmod(index, 2)
            family = FAMILIES[slot]
            shape = [2304 if slot == 0 else 1152, 2304]
            prefix = f"expert-{expert:03}.{family}"
            size = shape[0] * shape[1] * 3 // 8
            if (item["expert"], item["family"], item["shape"], item["codes"], item["bytes"]) != (
                    expert, family, shape, prefix + ".k3", size):
                raise ValueError(f"unexpected descriptor for {prefix}")
            payload = checked_bytes(path / (prefix + ".k3"), size, item["sha256"])
            sidecars = []
            for suffix, count, digest in zip(("suh", "svh"), shape, item["sidecar_sha256"], strict=True):
                raw = checked_bytes(path / f"{prefix}.{suffix}.f16", 2 * count, digest)
                sidecars.append(np.frombuffer(raw, "<f2"))
            shadows[slot].append(dense_override(ckpt, layer, family, expert, payload, sidecars))
        overrides[layer] = shadows
    return overrides


@torch.inference_mode()
def run(model_dir, output):
    root = output.resolve(strict=True)
    ckpt = Checkpoint(model_dir)
    main = load_json(root / "comparison.json", 1 << 20)
    inputs = root / "input-ids.json"
    if main["source"] != ckpt.revision or transformers.__version__ != main["transformer_version"]:
        raise ValueError("reference revision differs from the original experiment")
    if inputs.is_symlink() or inputs.stat().st_size > 1 << 20 or sha256_file(inputs) != main["input_sha256"]:
        raise ValueError("unexpected input snapshot")
    holdout = load_json(inputs, 1 << 20)["holdout"]
    if len(holdout) != 16 or any(len(s["ids"]) != 96 or any(
        type(t) is not int or not 0 <= t < ckpt.config["vocab_size"] for t in s["ids"]
    ) for s in holdout):
        raise ValueError("unexpected held-out token IDs")

    torch.set_float32_matmul_precision("highest")
    model = load_teacher(ckpt)
    native = capture_hidden(model, holdout)
    with replace_layers(model, source_shadows(ckpt)):
        dense = capture_hidden(model, holdout)
    results = {"source_dense_control": evaluate(model, holdout, native, dense)}
    for mode in ("calibrated", "identity"):
        layers = read_layers(ckpt, root, mode)
        with replace_layers(model, layers):
            candidate = capture_hidden(model, holdout)
        results[mode] = {
            "packed_source": evaluate(model, holdout, native, candidate),
            "dense_source": evaluate(model, holdout, dense, candidate),
        }
        print(mode, {k:v for k,v in results[mode]["dense_source"].items() if k != "windows"}, flush=True)
        if mode == "calibrated":
            for layer in LAYERS:
                with replace_layers(model, {layer: layers[layer]}):
                    results[f"calibrated_layer_{layer}"] = evaluate(model, holdout, native)
        del layers
    write_json(root / "matched-comparison.json", dict(source=ckpt.revision,
               input_sha256=main["input_sha256"], results=results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.model, args.output)
