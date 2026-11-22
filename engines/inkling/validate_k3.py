"""Compare original, matched dense, partial K3 and complete compact Mini on frozen input IDs."""
import argparse
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch

from engines.inkling.build_k3 import bounded_hash
from engines.inkling.calibrated_compare import capture_hidden, evaluate, write_json
from engines.inkling.checkpoint import Checkpoint, E2M1, LOCK, SHARD
from engines.inkling.compact import CompactExperts, Decoder, load_compact, text_weights, validate_files
from engines.inkling.reference_experts import ReferenceExperts, load_teacher, load_text
from tools.compare_manifests import load_json
from tools.gem16_compile.trellis35_artifact import sha256_file


class SourceMatrix:
    """Original source matrix in exactly the inner units of the dense replay GEMM."""
    def __init__(self, f, prefix, nvfp4, table):
        self.nvfp4 = nvfp4
        self.table = table
        self.codes = f.get_tensor(prefix).cuda().view(torch.uint8)
        self.scales = f.get_tensor(prefix + "_scale").cuda()
        if not nvfp4:
            self.scales = self.scales.view(torch.float8_e8m0fnu)

    def __getitem__(self, expert):
        data = self.codes[expert]
        if self.nvfp4:
            values = torch.stack((data & 15, data >> 4), dim=-1)
            x = self.table[values.int()].reshape(len(data), -1, 16)
        else:
            x = data.view(torch.float8_e4m3fn).float().reshape(len(data), -1, 32)
        return (x * self.scales[expert].float().unsqueeze(-1)).flatten(1).bfloat16()


class DenseControl(ReferenceExperts):
    def __init__(self, ckpt, layer, table):
        super().__init__(ckpt, layer)
        self.table = table

    def operands(self):
        nv = self.layer < 20
        matrices, ops = [], []
        with safe_open(self.ckpt.shard, framework="pt") as f:
            for tag in ("w13", "w2"):
                key = f"model.llm.layers.{self.layer}.mlp.experts.{tag}_weight"
                matrices.append(SourceMatrix(f, key, nv, self.table))
                outer = None
                if nv:
                    peak = f.get_tensor(key+"_amax").cuda()
                    denom = f.get_tensor(key+"_outer_scale_denominator").cuda()
                    outer = (peak, (1536. * denom).reciprocal())
                ops.append((None, None, outer))
        self.override = tuple(matrices)
        return ops

    def forward(self, x, ids, weights):
        try:
            return super().forward(x, ids, weights)
        finally:
            self.override = None


def calibration_reference(capdir, ckpt):
    report = load_json(capdir / "capture.json", 2 << 20)
    if report["source"] != ckpt.revision:
        raise ValueError("unexpected reference revision")
    for name, maximum in (("input-ids.json", 2 << 20), ("reference.safetensors", 16 << 20)):
        bounded_hash(capdir / name, maximum, report["files"][name])
    hold = load_json(capdir / "input-ids.json", 2 << 20)["holdout"]
    if len(hold) != 24 or any(len(row["ids"]) != 96 or any(
            type(t) != int or not 0 <= t < 201024 for t in row["ids"]) for row in hold):
        raise ValueError("invalid held-out input snapshot")
    hidden = load_file(str(capdir / "reference.safetensors"))["hidden"]
    if hidden.shape != (24, 96, 2304) or hidden.dtype != torch.bfloat16 or not hidden.isfinite().all():
        raise ValueError("invalid teacher reference states")
    return report, hold, hidden


def attach_layers(model, ckpt, root, layers):
    manifest = load_json(root / "build.json", 1 << 20)
    if manifest["identity"]["source"] != ckpt.revision:
        raise ValueError("source mismatch")
    decoder = Decoder("cuda")
    with safe_open(ckpt.shard, framework="pt") as f:
        multipliers = {n:f.get_tensor(n).cuda() for n in f.keys() if ".mlp.experts." in n and
                       n.endswith(("_weight_amax", "_weight_outer_scale_denominator"))}
    for i in layers:
        name = f"layer-{i:02}.safetensors"
        bounded_hash(root / name, 385_000_000, manifest["files"][name]["sha256"])
        model.model.layers[i].mlp.experts = CompactExperts(root / name, i, multipliers, decoder, 6 <= i < 18)


@torch.inference_mode()
def run(args):
    torch.set_float32_matmul_precision("highest")
    ckpt = Checkpoint(args.source)
    locked = next(e for e in load_json(LOCK)["files"] if e["path"] == SHARD)
    bounded_hash(ckpt.shard, locked["size"], locked["sha256"])
    capture, hold, original = calibration_reference(args.capture, ckpt)
    mode = args.mode
    if mode in ("full", "fp8"):
        if mode == "full":
            model = load_compact(args.checkpoint, cache_core=True)
        else:
            state = load_json(args.checkpoint / "build.json", 1 << 20)
            text = args.checkpoint / "text.safetensors"
            bounded_hash(text, 2 << 30, state["files"][text.name]["sha256"])
            dense, _ = text_weights(text)
            model = load_text(ckpt.config, dense)
            del dense
            for i, layer in enumerate(model.model.layers):
                layer.mlp.experts = ReferenceExperts(ckpt, i)
        with safe_open(ckpt.shard, framework="pt") as f:
            # Match Transformers' Inkling2UnpadVocab conversion on the original head.
            original_head = f.get_tensor("model.llm.unembed.weight")[:ckpt.config["unpadded_vocab_size"]].cuda()
            if original_head.shape != model.lm_head.weight.shape:
                raise ValueError("reference and candidate output vocabularies differ")
        project = lambda x: torch.nn.functional.linear(x, original_head)
    else:
        model = load_teacher(ckpt)
        project = model.lm_head
        if mode == "control":
            table = torch.tensor(E2M1, device="cuda")
            for i, layer in enumerate(model.model.layers):
                layer.mlp.experts = DenseControl(ckpt, i, table)
        else:
            if mode == "experts":
                validate_files(args.checkpoint)
            selected = {"core4":range(6, 10), "core12":range(6, 18),
                        "prefix18":range(18), "experts":range(24)}[mode]
            attach_layers(model, ckpt, args.checkpoint, selected)
    states = []
    for i in range(0, len(hold), 4):
        states.extend(capture_hidden(model, hold[i:i+4]))
        print(f"{mode} {i+4}/{len(hold)} windows", flush=True)
    score = evaluate(model, hold, original, states, reference_projection=project)
    metrics = {"source":ckpt.revision, "input_sha256":capture["files"]["input-ids.json"],
               "mode":mode, "packed_source":score}
    if mode == "control":
        path = args.capture / "matched-reference.safetensors"
        save_file({"hidden":torch.stack(states)}, str(path))
        metrics["hidden_sha256"] = sha256_file(path)
    else:
        ref = load_json(args.capture / "quality-control.json", 1 << 20)
        if ref["input_sha256"] != metrics["input_sha256"] or ref["source"] != ckpt.revision:
            raise ValueError("mismatched dense reference")
        if abs(score["reference_nll"] - ref["packed_source"]["reference_nll"]) > 1e-6:
            raise ValueError("original projection disagrees with the frozen teacher's likelihood")
        path = args.capture / "matched-reference.safetensors"
        bounded_hash(path, 16 << 20, ref["hidden_sha256"])
        matched = load_file(str(path))["hidden"]
        if matched.shape != original.shape or matched.dtype != original.dtype or not matched.isfinite().all():
            raise ValueError("invalid dense reference")
        metrics["dense_source"] = evaluate(model, hold, matched, states, reference_projection=project)
        state = load_json(args.checkpoint / "build.json", 1 << 20)
        if state["identity"]["capture_sha256"] != sha256_file(args.capture/"capture.json"):
            raise ValueError("evaluated different calibration")
        active = {"fp8":(), "core4":range(6, 10), "core12":range(6, 18),
                  "prefix18":range(18), "experts":range(24), "full":range(24)}[mode]
        metrics["layer_hashes"] = {n:v["sha256"] for n,v in state["files"].items()
                                   if n.startswith("layer-") and int(n[6:8]) in active}
        if mode in ("full", "fp8"):
            metrics["text_sha256"] = state["files"]["text.safetensors"]["sha256"]
        if mode == "full":
            metrics["manifest_sha256"] = sha256_file(args.checkpoint / "checkpoint.json")
    write_json(args.capture / f"quality-{mode}.json", metrics)
    print({k:v for k,v in score.items() if k != "windows"}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("control", "fp8", "core4", "core12", "prefix18", "experts", "full"))
    p.add_argument("source", type=Path)
    p.add_argument("capture", type=Path)
    p.add_argument("checkpoint", type=Path)
    run(p.parse_args())
