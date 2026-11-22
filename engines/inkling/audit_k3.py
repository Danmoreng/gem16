"""Measure compact text weight fidelity against every published source expert and matrix."""
import argparse
from collections import defaultdict
import math
from pathlib import Path

from safetensors import safe_open
import torch

from engines.inkling.calibrated_compare import write_json
from engines.inkling.checkpoint import Checkpoint, DENSE, LOCK, SHARD
from engines.inkling.compact import Decoder, GEOMETRY, validate_files
from engines.inkling.build_k3 import bounded_hash
from tools.compare_manifests import load_json
from tools.gem16_compile.trellis35_artifact import sha256_file


def energies(reference, converted):
    x = reference.reshape(-1).double()
    y = converted.reshape(-1).double()
    diff = x - y
    return torch.stack((torch.dot(x, x), torch.dot(y, y), torch.dot(diff, diff)))


def fidelity(values):
    x, y, err = values
    if not all(math.isfinite(v) for v in values) or min(x, y) <= 0:
        raise ValueError("invalid weight reconstruction energy")
    return dict(relative_l2=math.sqrt(err/x), cosine=(x+y-err)/(2*math.sqrt(x*y)))


@torch.inference_mode()
def run(source, root, output, completed_shards=False):
    manifest = load_json(root / "build.json", 1 << 20) if completed_shards else validate_files(root)
    partial = output.with_suffix(".partial.json")
    ck = Checkpoint(source)
    shard = next(e for e in load_json(LOCK)["files"] if e["path"] == SHARD)
    bounded_hash(ck.shard, shard["size"], shard["sha256"])
    decoder = Decoder("cuda")
    if manifest["identity"]["source"] != ck.revision:
        raise ValueError("audit source mismatch")
    signature = {"build":manifest["identity"], "audit_sha256":sha256_file(Path(__file__))}
    progress = load_json(partial, 1 << 20) if partial.exists() else dict(signature=signature, layers={})
    if progress["signature"] != signature:
        raise ValueError("audit cannot resume with different inputs")
    entries = progress["layers"]
    for layer in range(24):
        name = f"layer-{layer:02}.safetensors"
        if completed_shards and name not in manifest["files"]:
            continue
        digest = manifest["files"][name]["sha256"]
        if completed_shards:
            bounded_hash(root / name, 385_000_000, digest)
        if name in entries:
            if entries[name]["sha256"] != digest:
                raise ValueError("changed layer since audit")
            continue
        count = 0
        with safe_open(root / name, framework="pt") as f:
            tensors = {n:f.get_tensor(n) for n in f.keys()}
            per_expert = []
            for i in range(128):
                gate, up, down = ck.expert(layer, i)
                parts = []
                for family in GEOMETRY:
                    restored = decoder.restore(*(tensors[family+"."+k][i] for k in ("codes", "suh", "svh")))
                    if family == "gate_up":
                        for j, part in enumerate((gate, up)):
                            parts.append(energies(torch.from_numpy(part).cuda(), restored[j*1152:(j+1)*1152]))
                    else:
                        parts.append(energies(torch.from_numpy(down).cuda(), restored))
                per_expert.append(torch.stack(parts))
                count += gate.size + up.size + down.size
        e = torch.stack(per_expert)
        by_expert = e.sum(1)
        worst = int((by_expert[:,2]/by_expert[:,0]).argmax())
        by_family = e.sum(0)
        entries[name] = dict(layer=layer, sha256=digest, count=count, energy=by_family.sum(0).tolist(),
                             families={n:fidelity(v) for n,v in zip(("gate","up","down"), by_family.tolist())},
                             worst_expert=worst, worst=fidelity(by_expert[worst].tolist()))
        write_json(partial, progress)
        print(f"audited layer {layer}", flush=True)
    if completed_shards:
        return
    layers = [entries[f"layer-{i:02}.safetensors"] for i in range(24)]
    count = sum(row["count"] for row in layers)
    total = [math.fsum(row["energy"][i] for row in layers) for i in range(3)]
    if count != 24*128*3*1152*2304:
        raise ValueError("failed to account for all routed weights")

    family_energy = defaultdict(lambda:torch.zeros(3, device="cuda", dtype=torch.float64))
    copies = dense_count = 0
    with safe_open(ck.shard, framework="pt") as f, safe_open(root/"text.safetensors", framework="pt") as out:
        for name in out.keys():
            if name.endswith(".row_scale"):
                continue
            original, compact = f.get_tensor(name), out.get_tensor(name)
            family = name.split(".")[-2]
            if family not in DENSE:
                if (original.dtype != compact.dtype or original.shape != compact.shape or
                    not torch.equal(original.reshape(-1).view(torch.uint8), compact.reshape(-1).view(torch.uint8))):
                    raise ValueError(f"source precision copy mismatch: {name}")
                copies += 1
                continue
            scale = out.get_tensor(name + ".row_scale")
            dense_count += original.numel()
            for start in range(0, len(compact), 1024):
                rows = slice(start, start+1024)
                restored = compact[rows].cuda().float() * scale[rows].cuda().float()
                family_energy[family] += energies(original[rows].cuda(), restored)
    write_json(output, dict(source=ck.revision, manifest_sha256=sha256_file(root/"checkpoint.json"),
               k3_weights=count, all_k3=fidelity(total), layers=layers, dense_fp8_weights=dense_count,
               all_fp8=fidelity(torch.stack(list(family_energy.values())).sum(0).tolist()),
               dense_families={k:fidelity(v.tolist()) for k,v in family_energy.items()}, bitwise_copied_tensors=copies))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("source", "checkpoint", "output"):
        p.add_argument(n, type=Path)
    p.add_argument("--completed-shards", action="store_true", help="audit the finished shards of a running build")
    args = p.parse_args()
    run(args.source, args.checkpoint, args.output, args.completed_shards)
