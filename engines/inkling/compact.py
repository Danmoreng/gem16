"""Read and replay an Inkling K3 text artifact without access to its source shard.

This is an offline quality diagnostic. Dense reconstruction, host streaming and
full-sequence attention are explicit and do not implement a resident GEM 16 session.
"""
import argparse
import hashlib
import json
from pathlib import Path

from safetensors import safe_open
from tokenizers import Tokenizer
import torch

from engines.inkling.build_k3 import ASSETS, FORMAT, GEOMETRY, bounded_hash
from engines.inkling.checkpoint import DENSE, LOCK, SHARD
from engines.inkling.reference_experts import ReferenceExperts, load_text
from tools.compare_manifests import load_json
from tools.gem16_compile.trellis35_artifact import _mul1_codebook
from tools.gem16_compile.trellis35_quant import TENSOR_CORE_INVERSE_PERMUTATION, hadamard_128

# Canonical name/dtype/shape map derived from the locked source header and FP8 conversion contract.
TEXT_SCHEMA = "bbd6440ab1bd58d7805322280ef2e6b3f294b97d98c822ebb8995833866b7f27"


def validate_files(root):
    header = root / "checkpoint.json"
    if header.is_symlink():
        raise ValueError("linked checkpoint manifest")
    manifest = load_json(header, 1 << 20)
    lock = load_json(LOCK)
    identity = manifest["identity"]
    shard = next(x for x in lock["files"] if x["path"] == SHARD)
    geometry = {"layers":24, "per_layer":128, "weight_bits":3, "codebook_id":2,
                "gate_up":"gate_then_up", "orientation":"input_output", "sidecars":"F16"}
    if (identity["format"] != FORMAT or identity["source"] != lock["revision"]
            or identity["source_shard_sha256"] != shard["sha256"] or manifest["experts"] != geometry
            or manifest["profile"] != "experimental-text"):
        raise ValueError("unsupported checkpoint format, source revision or expert encoding")
    expected = {r["path"]:r for r in lock["files"] if r["path"] in ASSETS}
    limits = {n: r["size"] for n, r in expected.items()}
    limits.update({f"layer-{i:02}.safetensors":385_000_000 for i in range(24)})
    limits["text.safetensors"] = 2 << 30
    if set(manifest["files"]) != set(limits):
        raise ValueError("incomplete or unknown checkpoint files")
    for name, limit in limits.items():
        entry = manifest["files"][name]
        path = root / name
        if path.stat().st_size != entry["size"] or (name in expected and entry["sha256"] != expected[name]["sha256"]):
            raise ValueError(f"unexpected file description: {name}")
        bounded_hash(path, limit, entry["sha256"])
    return manifest


def text_weights(path):
    dense = {}
    multipliers = {}
    with safe_open(path, framework="pt", device="cpu") as f:
        schema = {k:[f.get_slice(k).get_dtype(), f.get_slice(k).get_shape()] for k in f.keys()}
        encoded = json.dumps(schema, sort_keys=True, separators=(",", ":")).encode()
        if hashlib.sha256(encoded).hexdigest() != TEXT_SCHEMA:
            raise ValueError("unexpected compact text tensor schema")
        for name in f.keys():
            if name.endswith(".row_scale"):
                continue
            t = f.get_tensor(name)
            if ".mlp.experts." in name:
                if not t.isfinite().all() or (t < 0).any() or ("denominator" in name and (t <= 0).any()):
                    raise ValueError("invalid source-activation scale")
                multipliers[name] = t.cuda()
            elif name.split(".")[-2] in DENSE:
                scale = f.get_tensor(name + ".row_scale")
                if not scale.isfinite().all() or (scale <= 0).any():
                    raise ValueError(f"invalid FP8 scale for {name}")
                result = torch.empty(t.shape, dtype=torch.bfloat16)
                for i in range(0, len(t), 256):
                    chunk = t[i:i+256].float() * scale[i:i+256].float()
                    if not chunk.isfinite().all():
                        raise ValueError(f"nonfinite FP8 row in {name}")
                    result[i:i+len(chunk)] = chunk.bfloat16()
                dense[name] = result
            else:
                if not t.isfinite().all():
                    raise ValueError(f"nonfinite tensor {name}")
                dense[name] = t
    return dense, multipliers


class Decoder:
    """Inverse Mul1 K3 packing and rotations for the dense quality control."""
    def __init__(self, device):
        # Each 16-bit state ends at its branch's third bit. Words are swapped in pairs on disk.
        end = 3 * (torch.tensor(TENSOR_CORE_INVERSE_PERMUTATION, device=device) + 1) - 1
        self.word = (end // 16) ^ 1
        self.previous = ((end // 16 - 1) % 48) ^ 1
        self.shift = (15 - end % 16).int()
        self.table = torch.tensor(_mul1_codebook(), device=device)
        self.h = torch.tensor(hadamard_128(), device=device)
        self.device = device

    def restore(self, codes, suh, svh):
        r, c = suh.numel(), svh.numel()
        words = codes.to(self.device).view(torch.uint16).int().view(-1, 48)
        state = (((words[:, self.previous] << 16) | words[:, self.word]) >> self.shift) & 0xffff
        tiles = self.table[state].view(r//16, c//16, 16, 16)
        x = tiles.transpose(1, 2).reshape(r//128, 128, c).double()
        x = (self.h @ x).reshape(r, c) * suh.to(self.device, torch.float64)[:, None]
        x = (x.reshape(-1, 128) @ self.h).reshape(r, c) * svh.to(self.device, torch.float64)
        return x.T.float()


class ExpertMatrix:
    def __init__(self, file, family, decoder, factor, cache):
        r, c = GEOMETRY[family]
        self.data = []
        for key, width, dtype in (("codes", r*c*3//8, torch.uint8), ("suh", r, torch.float16),
                                  ("svh", c, torch.float16)):
            t = file.get_tensor(f"{family}.{key}")
            if t.shape != (128, width) or t.dtype != dtype or (key != "codes" and not t.isfinite().all()):
                raise ValueError(f"invalid {family}.{key}")
            self.data.append(t)
        self.family, self.decoder, self.factor = family, decoder, factor
        self.cache = {} if cache else None

    def __getitem__(self, expert):
        if self.cache is not None and expert in self.cache:
            return self.cache[expert]
        matrix = self.decoder.restore(*(t[expert] for t in self.data))
        if self.family == "gate_up":
            matrix = matrix.reshape(2, 1152, 2304).transpose(0, 1).reshape(2304, 2304)
        if self.factor is not None:
            factor = self.factor[expert]
            if factor:
                matrix /= factor
            elif matrix.count_nonzero():
                raise ValueError("nonzero reconstruction for zero-scale expert")
        weight = matrix.bfloat16().contiguous()
        if self.cache is not None:
            self.cache[expert] = weight.cpu()
        return weight


class CompactExperts(ReferenceExperts):
    def __init__(self, path, layer, multipliers, decoder, cache):
        super().__init__(None, layer)
        self.native = []
        matrices = []
        with safe_open(path, framework="pt", device="cpu") as f:
            if set(f.keys()) != {a+"."+b for a in GEOMETRY for b in ("codes", "suh", "svh")}:
                raise ValueError(f"unexpected K3 tensors in layer {layer}")
            for family, tag in zip(GEOMETRY, ("w13", "w2")):
                outer, factor = None, None
                if layer < 20:
                    key = f"model.llm.layers.{layer}.mlp.experts.{tag}_weight"
                    peak, denom = multipliers[key+"_amax"], multipliers[key+"_outer_scale_denominator"]
                    outer = (peak, (1536. * denom).reciprocal())
                    factor = (peak / denom).cpu().tolist()
                self.native.append((None, None, outer))
                matrices.append(ExpertMatrix(f, family, decoder, factor, cache))
        self.override = tuple(matrices)

    def operands(self):
        return self.native


def load_experts(root, multipliers, cache_core):
    decoder = Decoder("cuda")
    return [CompactExperts(root / f"layer-{i:02}.safetensors", i, multipliers, decoder,
                           cache=cache_core and 6 <= i < 18) for i in range(24)]


def load_compact(root, cache_core=False):
    validate_files(root)
    config = load_json(root / "config.json", 1 << 20)["text_config"]
    dense, multipliers = text_weights(root / "text.safetensors")
    model = load_text(config, dense)
    del dense
    experts = load_experts(root, multipliers, cache_core)
    for i, layer in enumerate(model.model.layers):
        layer.mlp.experts = experts[i]
    return model


@torch.inference_mode()
def next_token(root, prompt):
    torch.set_float32_matmul_precision("highest")
    model = load_compact(root)
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    ids = tok.encode(prompt, add_special_tokens=False).ids
    if not 1 <= len(ids) <= 256:
        raise ValueError("standalone diagnostic accepts 1..256 prompt tokens")
    logits = model(input_ids=torch.tensor([ids], device="cuda"), use_cache=False, logits_to_keep=1).logits
    top = int(logits[0, -1].argmax())
    print(json.dumps({"ids":ids, "next_id":top, "next_text":tok.decode([top])}, ensure_ascii=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("prompt")
    args = p.parse_args()
    next_token(args.checkpoint, args.prompt)
