"""Compare native whole-prompt logits with the pinned source on the frozen 24 coding windows."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from safetensors import safe_open
import torch

from .build_k3 import bounded_hash
from .calibrated_compare import score
from .checkpoint import Checkpoint, LOCK, SHARD
from .validate_k3 import calibration_reference
from tools.compare_manifests import load_json
from tools.experiment_scratch import experiment_scratch
from tools.gem16_compile.trellis35_artifact import sha256_file


@torch.inference_mode()
def compare(args):
    source = Checkpoint(args.source)
    locked = next(f for f in load_json(LOCK)["files"] if f["path"] == SHARD)
    bounded_hash(source.shard, locked["size"], locked["sha256"])
    capture, windows, hidden = calibration_reference(args.capture, source)
    vocab = source.config["unpadded_vocab_size"]
    cap = source.config["final_logit_softcapping"]
    with safe_open(source.shard, framework="pt") as tensors:
        head = tensors.get_tensor("model.llm.unembed.weight")[:vocab].cuda()
    totals = Counter()
    reports = []
    with args.binary.open("rb") as executable, experiment_scratch("inkling-source-replay", expected_gib=.12) as directory:
        binary_hash = hashlib.file_digest(executable, "sha256").hexdigest()
        fd = executable.fileno()
        path = directory / "row-logits.f32"
        for index, window in enumerate(windows):
            tokens = window["ids"]
            command = [args.binary, "replay-all", args.checkpoint, str(len(tokens)), path, str(len(tokens))]
            if args.tensor_prefill:
                command.append("--tensor-prefill")
            subprocess.run(command, executable=f"/proc/self/fd/{fd}", pass_fds=(fd,), input=" ".join(map(str, tokens)), text=True, check=True)
            if path.stat().st_size != len(tokens) * vocab * 4:
                raise RuntimeError("incomplete native logit stream")
            logits = np.memmap(path, dtype="<f4", mode="r", shape=(len(tokens), vocab))
            counts = Counter()
            for start in range(0, len(tokens) - 1, 16):
                end = min(start + 16, len(tokens) - 1)
                x = torch.nn.functional.linear(hidden[index, start:end].cuda(), head)
                reference = torch.tanh(x.float() / cap) * cap
                trial = torch.from_numpy(logits[start:end].copy()).cuda()
                if not trial.isfinite().all():
                    raise RuntimeError(f"nonfinite native logits in window {index}")
                labels = torch.tensor(tokens[start + 1:end + 1], device="cuda")
                counts.update(score(reference, trial, labels))
            del logits
            reports.append(dict(file=window["file"], start=window["start"], **counts))
            totals.update(counts)
    n = totals["tokens"]
    return dict(source=source.revision, ids_sha256=capture["files"]["input-ids.json"],
                binary_sha256=binary_hash, manifest_sha256=sha256_file(args.checkpoint / "checkpoint.json"),
                prefill_backend="tensor-k3" if args.tensor_prefill else "strict", kv="int8", tokens=n,
                same_top1=totals["same"], reference_nll=totals["ref_nll"]/n, candidate_nll=totals["nll"]/n,
                reference_top1_correct=totals["ref_correct"], candidate_top1_correct=totals["correct"],
                mean_kl=totals["kl"]/n, windows=reports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "capture", "checkpoint"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--binary", type=Path, default=Path("build/inkling-native/inkling-bench"))
    parser.add_argument("--tensor-prefill", action="store_true")
    print(json.dumps(compare(parser.parse_args()), indent=2, allow_nan=False))
