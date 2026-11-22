"""Build a self-contained fixed-loop Mini K3 + FP8 experimental text checkpoint."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
from safetensors import safe_open
from safetensors.torch import save_file
import torch

from engines.inkling.calibrated_compare import ROOT, write_json
from engines.inkling.checkpoint import Checkpoint, DENSE, LOCK, SHARD
from tools.compare_manifests import load_json
from tools.experiment_scratch import experiment_scratch
from tools.gem16_compile.trellis35 import finalize_hessian, regularize_weight
from tools.gem16_compile.trellis35_artifact import NativeTools, sha256_file

FORMAT = "gem16.inkling2-mini.text.k3-fp8.v1"
GEOMETRY = {"gate_up": (2304, 2304), "down": (1152, 2304)}
ASSETS = ("config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json", "chat_template.jinja")
ORDER = (6, 7, 8, 9, *range(10, 18), *range(6), *range(18, 24))


def bounded_hash(path, limit, digest=None):
    if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= limit:
        raise ValueError(f"unexpected regular file or size: {path}")
    value = sha256_file(path)
    if digest is not None and value != digest:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return value


def fp8_rows(weight):
    if weight.dtype != torch.bfloat16 or weight.ndim != 2:
        raise ValueError("expected BF16 matrix")
    codes = torch.empty_like(weight, dtype=torch.float8_e4m3fn)
    scales = torch.empty((len(weight), 1), dtype=torch.bfloat16)
    for i in range(0, len(weight), 256):
        x = weight[i:i+256].float()
        if not x.isfinite().all():
            raise ValueError("non-finite dense weight")
        peak = x.abs().amax(dim=1, keepdim=True)
        scale = (peak / 448.).bfloat16()
        scale = torch.where(peak == 0, 1., scale.float().clamp_min(2.**-133)).bfloat16()
        scales[i:i+len(x)] = scale
        codes[i:i+len(x)] = (x / scale.float()).clamp(-448, 448).to(codes.dtype)
    return codes, scales


def encode_text(ckpt, dest):
    data = {}
    with safe_open(ckpt.shard, framework="pt", device="cpu") as f:
        for name in f.keys():
            if not name.startswith("model.llm."):
                continue
            if ".mlp.experts." in name and not name.endswith(("_weight_amax", "_weight_outer_scale_denominator")):
                continue
            t = f.get_tensor(name)
            if name.split(".")[-2] in DENSE:
                data[name], data[name + ".row_scale"] = fp8_rows(t)
            else:
                data[name] = t
        save_file(data, str(dest))


def encode_layer(ckpt, native, capdir, capture, layer, dest):
    cal = capdir / f"layer-{layer:02}.safetensors"
    bounded_hash(cal, 27_000_000, capture["files"][cal.name])
    with safe_open(cal, framework="pt", device="cpu") as f:
        counts = f.get_tensor("counts")
        visits = 3 if 6 <= layer < 18 else 1
        if counts.shape != (visits, 128) or (counts < 0).any() or not (counts.sum(1) == capture["tokens"] * 8).all():
            raise ValueError(f"unexpected calibration coverage at {layer}")
        hessians = {}
        for family, (rows, _) in GEOMETRY.items():
            gram = f.get_tensor(family)
            if gram.shape != (rows, rows) or gram.dtype != torch.float32:
                raise ValueError("unexpected calibration geometry")
            hessians[family] = finalize_hessian(gram.numpy(), int(counts.sum()), seed=0,
                                                 domain=f"inkling-{layer}-{family}")

    data = {}
    for family, (rows, cols) in GEOMETRY.items():
        data[family + ".codes"] = np.empty((128, rows*cols*3//8), dtype=np.uint8)
        data[family + ".suh"] = np.empty((128, rows), dtype="<f2")
        data[family + ".svh"] = np.empty((128, cols), dtype="<f2")
    with experiment_scratch("inkling-k3", expected_gib=1) as scratch:
        for expert in range(128):
            gate, up, down = ckpt.expert(layer, expert)
            for family, matrix in (("gate_up", np.concatenate((gate, up)).T), ("down", down.T)):
                h = hessians[family]
                reg = regularize_weight(matrix, h.input_signs, seed=0, domain=f"inkling-{layer}-{family}-{expert}")
                c = native.compile_candidate(reg, h, 3, scratch / family)
                for suffix, path, dtype in (("codes", c.payload_path, "u1"), ("suh", c.suh_path, "<f2"),
                                             ("svh", c.svh_path, "<f2")):
                    data[f"{family}.{suffix}"][expert] = np.fromfile(path, dtype)
            if (expert + 1) % 32 == 0:
                print(f"layer {layer:02} experts {expert+1}/128", flush=True)
    save_file({k:torch.from_numpy(v) for k,v in data.items()}, str(dest))


def build(args):
    ckpt = Checkpoint(args.source)
    lock = {r["path"]:r for r in load_json(LOCK)["files"]}
    bounded_hash(ckpt.shard, lock[SHARD]["size"], lock[SHARD]["sha256"])
    capfile = args.capture / "capture.json"
    capture = load_json(capfile, 2 << 20)
    if capture["source"] != ckpt.revision:
        raise ValueError("capture source mismatch")
    native = NativeTools(args.bin_dir / "gem16-trellis35-quantize", args.bin_dir / "gem16-trellis35-ldlq")
    compiler = [Path(__file__), ROOT / "engines/inkling/checkpoint.py",
                *[ROOT / "tools/gem16_compile" / n for n in ("trellis35.py", "trellis35_artifact.py", "trellis35_quant.py")]]
    identity = dict(format=FORMAT, source=ckpt.revision, source_shard_sha256=lock[SHARD]["sha256"],
                    capture_sha256=sha256_file(capfile), encoder_sha256=sha256_file(native.quantize),
                    ldlq_sha256=sha256_file(native.ldlq), scripts={p.name:sha256_file(p) for p in compiler},
                    numpy=np.__version__, torch=torch.__version__, seed=0, sigma_reg=.025)
    dest = args.output.absolute()
    dest.parent.mkdir(parents=True, exist_ok=True)
    stage = dest.with_name("." + dest.name + ".building")
    if stage.is_symlink() or dest.exists() or dest.is_symlink():
        raise ValueError("destination is already published or invalid")
    stage.mkdir(exist_ok=True)
    with (stage / "build.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        journal = stage / "build.json"
        if journal.exists():
            state = load_json(journal, 1 << 20)
            if state["identity"] != identity:
                raise ValueError("incompatible partial build")
        else:
            state = dict(identity=identity, files={})
            write_json(journal, state)
        files = state["files"]

        def complete(name, limit):
            if name not in files:
                return False
            bounded_hash(stage / name, limit, files[name]["sha256"])
            return True

        def record(name, path):
            files[name] = dict(size=path.stat().st_size, sha256=sha256_file(path))
            path.replace(stage / name)
            write_json(journal, state)

        with tempfile.TemporaryDirectory(prefix="writing-", dir=stage) as tmp:
            work = Path(tmp)
            for name in ASSETS:
                if not complete(name, lock[name]["size"]):
                    bounded_hash(args.source / name, lock[name]["size"], lock[name]["sha256"])
                    shutil.copyfile(args.source / name, work / name)
                    record(name, work / name)
            name = "text.safetensors"
            if not complete(name, 2 << 30):
                encode_text(ckpt, work / name)
                record(name, work / name)
            pending = {}
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                for layer in ORDER:
                    name = f"layer-{layer:02}.safetensors"
                    if not complete(name, 385_000_000):
                        job = pool.submit(encode_layer, ckpt, native, args.capture, capture, layer, work / name)
                        pending[job] = name
                for job in as_completed(pending):
                    job.result()
                    name = pending[job]
                    record(name, work / name)
                    print(f"saved {name}", flush=True)

        names = {*ASSETS, "text.safetensors", *(f"layer-{i:02}.safetensors" for i in range(24))}
        if set(files) != names:
            raise ValueError("incomplete checkpoint")
        write_json(stage / "checkpoint.json", dict(identity=identity, files=files, profile="experimental-text",
                   experts={"layers":24,"per_layer":128,"weight_bits":3,"codebook_id":2,
                            "gate_up":"gate_then_up","orientation":"input_output","sidecars":"F16"},
                   dense="large BF16 matrices to row-wise E4M3FN + BF16 scale; remaining text tensors copied",
                   omitted=["vision", "source expert codes and block scales"], calibration_tokens=capture["tokens"],
                   calibration_input_sha256=capture["files"]["input-ids.json"]))
        # All checkpoint files are published in one directory rename.
        stage.rename(dest)
        print(f"published {dest}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("source", "capture", "bin_dir", "output"):
        p.add_argument(n, type=Path)
    p.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    build(p.parse_args())
