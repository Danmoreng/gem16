"""Collect the fixed Mini teacher's routed covariances for a complete offline K3 build."""
import argparse
from pathlib import Path

import numpy as np
from safetensors.torch import save_file
from tokenizers import Tokenizer
import torch
import transformers

from engines.inkling.calibrated_compare import (
    CALIBRATION, HOLDOUT, capture_hidden, corpus, forward_batch, write_json,
)
from engines.inkling.checkpoint import Checkpoint, LOCK
from engines.inkling.reference_experts import load_teacher
from tools.compare_manifests import load_json
from tools.gem16_compile.trellis35_artifact import sha256_file

EXTRA_CAL = ("docs/SERVER.md", "docs/MTP.md", "docs/CHECKPOINT_FORMAT.md", "docs/GEMMA4_26B_CHECKPOINT_COMPILER.md",
             "tools/teacher_forced_compare.py", "tools/generate_golden.py",
             "src/model/image.cpp", "tools/gem16_compile/trellis35_artifact.py")
EXTRA_HOLD = ("docs/STUDIO_STORAGE.md", "docs/CONSTRAINED_TOOL_DECODING_PLAN.md",
              "tools/validate_inference.py", "tools/generate_llama_golden.py")
FAMILIES = ("gate_up", "down")


@torch.inference_mode()
def collect(source, output):
    ckpt = Checkpoint(source)
    for item in load_json(LOCK)["files"]:
        path = source / item["path"]
        if path.is_symlink() or path.stat().st_size != item["size"] or sha256_file(path) != item["sha256"]:
            raise ValueError(f"unexpected source: {path}")
    tokenizer = Tokenizer.from_file(str(source / "tokenizer.json"))
    cal = corpus(tokenizer, CALIBRATION + EXTRA_CAL, 4, 256)
    hold = corpus(tokenizer, HOLDOUT + EXTRA_HOLD, 2, 96)
    if set(r["file"] for r in cal) & set(r["file"] for r in hold):
        raise ValueError("overlapping train and evaluation documents")
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "input-ids.json", {"calibration": cal, "holdout": hold})
    torch.set_float32_matmul_precision("highest")
    teacher = load_teacher(ckpt)
    sums = {}
    counts = {}
    for i, layer in enumerate(teacher.model.layers):
        counts[i] = torch.zeros((3 if 6 <= i < 18 else 1, 128), dtype=torch.int64)
        for family, width in zip(FAMILIES, (2304, 1152)):
            sums[i, family] = torch.zeros((width, width), device="cuda", dtype=torch.float64)

    def capture(i, visit, ids, gate, down):
        counts[i][visit] += torch.bincount(ids.flatten(), minlength=128)
        # Every token routes to eight experts. The gate input is identical at each dispatch.
        sums[i, "gate_up"].add_(gate.T @ gate, alpha=ids.size(1))
        sums[i, "down"].add_(down.T @ down)

    for layer in teacher.model.layers:
        layer.mlp.experts.capture_layer = capture
    for start in range(0, len(cal), 4):
        forward_batch(teacher, cal[start:start+4])
        print(f"calibration {start+4}/{len(cal)} windows", flush=True)
    tokens = sum(len(r["ids"]) for r in cal)
    files = {}
    for i, layer in enumerate(teacher.model.layers):
        layer.mlp.experts.capture_layer = None
        if not torch.all(counts[i].sum(1) == tokens * 8):
            raise RuntimeError(f"incomplete routes in layer {i}")
        path = output / f"layer-{i:02}.safetensors"
        capture_data = {f: sums.pop((i, f)).cpu().float() for f in FAMILIES}
        if not all(t.isfinite().all() for t in capture_data.values()):
            raise ValueError("non-finite calibration statistics")
        save_file(dict(capture_data, counts=counts[i]), str(path))
        files[path.name] = sha256_file(path)
    hidden = torch.stack(capture_hidden(teacher, hold)).contiguous()
    save_file({"hidden": hidden}, str(output / "reference.safetensors"))
    files["reference.safetensors"] = sha256_file(output / "reference.safetensors")
    files["input-ids.json"] = sha256_file(output / "input-ids.json")
    write_json(output / "capture.json", dict(source=ckpt.revision, tokens=tokens,
               math="routed Gram FP32, sum FP64, persisted FP32; pooled by physical layer and family",
               torch=torch.__version__, transformers=transformers.__version__, gpu=torch.cuda.get_device_name(),
               files=files, observations={i:c.tolist() for i,c in counts.items()}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    collect(a.source, a.output)
