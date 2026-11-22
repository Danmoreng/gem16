"""Inspect the pinned fixed-loop Mini source and decode individual routed experts.

Run from the repository root with python3 -m engines.inkling.checkpoint MODEL.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

from tools.compare_manifests import load_json, read_safetensors_header
from tools.gem16_compile.quantize_fp8 import decode_e4m3fn

LOCK = Path(__file__).resolve().parents[2] / "models/inkling-2-mini-source.lock.json"
SHARD = "model-00001-of-00001.safetensors"
# Acquisition verifies the full shard. Pinning its header also pins every tensor layout.
HEADER_BYTES = 148408
HEADER_SHA256 = "4b1fa8297cb1a0f6484c707bef69e7f0f81d08325ccf2c5b25b86d528f64acf2"
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)
E4M3 = np.array([np.nan if (b & 127) == 127 else decode_e4m3fn(b) for b in range(256)], np.float32)
DENSE = {"embed", "unembed", "wq_du", "wk_dv", "wv_dv", "wo_ud", "wr_du", "gate_attn"}


def visits(config):
    loop = config["loop_config"]
    start, end = loop["core_start"], loop["core_end"]
    order = [(i, None) for i in range(start)]
    order.extend((i, p) for p in range(loop["num_passes"]) for i in range(start, end))
    order.extend((i, None) for i in range(end, config["num_hidden_layers"]))
    return [dict(slot=slot, physical=i, core_pass=p, local=i in config["local_layer_ids"])
            for slot, (i, p) in enumerate(order)]


def dequantize(codes, scales, outer=None):
    """Decode one validated [out,in] source expert in FP32."""
    if outer is None:
        if np.any(scales == 255):
            raise ValueError("invalid UE8M0 scale")
        values = E4M3[codes]
        factors = np.ldexp(np.ones(scales.shape, np.float32), scales.astype(np.int32) - 127)
        group = 32
    else:
        amax, denominator = outer
        if not (np.isfinite(amax) and amax >= 0 and np.isfinite(denominator) and denominator > 0):
            raise ValueError("invalid NVFP4 outer scale")
        factors = E4M3[scales]
        values = np.empty((codes.shape[0], 2 * codes.shape[1]), np.float32)
        values[:, ::2] = E2M1[codes & 15]
        values[:, 1::2] = E2M1[codes >> 4]
        group = 16
    blocks = values.reshape(values.shape[0], -1, group)
    if factors.shape != blocks.shape[:2]:
        raise ValueError("source block scale geometry mismatch")
    blocks *= factors[:, :, None]
    if outer is not None:
        values *= np.float32(amax) / np.float32(denominator)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite reconstructed expert")
    return values


class Checkpoint:
    def __init__(self, directory):
        root = Path(directory).resolve(strict=True)
        lock = load_json(LOCK)
        self.revision = lock["revision"]
        entries = {f["path"]: f for f in lock["files"]}

        def checked_path(name):
            path = root / name
            if path.is_symlink() or not path.is_file() or path.stat().st_size != entries[name]["size"]:
                raise ValueError(f"expected a regular file of the locked size: {name}")
            return path

        def metadata(name):
            path = checked_path(name)
            if hashlib.sha256(path.read_bytes()).hexdigest() != entries[name]["sha256"]:
                raise ValueError(f"metadata differs from pinned revision: {name}")
            return load_json(path, entries[name]["size"])

        self.config = metadata("config.json")["text_config"]
        metadata("hf_quant_config.json")
        index = metadata("model.safetensors.index.json")
        self.shard = checked_path(SHARD)
        with self.shard.open("rb") as stream:
            if stream.read(8) != struct.pack("<Q", HEADER_BYTES):
                raise ValueError("unexpected fixed-Mini header size")
            if hashlib.sha256(stream.read(HEADER_BYTES)).hexdigest() != HEADER_SHA256:
                raise ValueError("unexpected fixed-Mini tensor header")
        self.tensors = read_safetensors_header(self.shard)
        if index["weight_map"] != dict.fromkeys(self.tensors, SHARD):
            raise ValueError("index/shard mismatch")
        self.schedule = visits(self.config)

    def expert(self, layer, expert):
        if not 0 <= layer < 24 or not 0 <= expert < 128:
            raise ValueError("invalid physical layer or expert ID")

        def read(name, dtype, item=None):
            t = self.tensors[name]
            shape = t["shape"] if item is None else t["shape"][1:]
            count = int(np.prod(shape, dtype=np.int64))
            dt = np.dtype(dtype)
            stride = count * dt.itemsize
            with self.shard.open("rb") as stream:
                stream.seek(t["byte_offset"] + (0 if item is None else item * stride))
                data = stream.read(stride)
            if len(data) != stride:
                raise ValueError(f"truncated tensor: {name}")
            return np.frombuffer(data, dtype=dt).reshape(shape)

        def matrix(family):
            name = f"model.llm.layers.{layer}.mlp.experts.{family}_weight"
            outer = None
            if layer < 20:
                outer = (read(name + "_amax", "<f4", expert).item(),
                         read(name + "_outer_scale_denominator", "<f4").item())
            return dequantize(read(name, "u1", expert), read(name + "_scale", "u1", expert), outer)

        fused = matrix("w13")
        return fused[::2], fused[1::2], matrix("w2")

    def inventory(self):
        counts = Counter()
        for name, tensor in self.tensors.items():
            if name.startswith("model.visual."):
                group = "vision"
            elif ".mlp.experts." in name:
                group = "source_experts_with_scales"
            elif name.split(".")[-2] in DENSE:
                group = "large_dense_bf16"
                counts["large_dense_rows"] += tensor["shape"][0]
            else:
                group = "remaining_text"
            counts[group] += tensor["byte_length"]
        return counts

    def memory(self, total_positions):
        c = self.config
        if not 1 <= total_positions <= c["model_max_length"]:
            raise ValueError("capacity outside model limits")
        counts = self.inventory()
        weights = c["num_hidden_layers"] * c["n_routed_experts"] * 3 * c["hidden_size"] * c["intermediate_size"]
        positions = sum(min(total_positions, c["sliding_window_size"]) if v["local"] else total_positions
                        for v in self.schedule)
        codes = positions * 2 * c["num_key_value_heads"] * c["head_dim"]
        return {
            "k3_expert_codes": weights * 3 // 8,
            "fp8_dense_codes": counts["large_dense_bf16"] // 2,
            "dense_row_scales": counts["large_dense_rows"] * 2,
            "remaining_text": counts["remaining_text"],
            "kv_codes": codes,
            "kv_group64_scales": codes // 64 * 2,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--capacity", type=int, nargs="+", default=[65536, 131072, 200000, 208000])
    args = parser.parse_args()
    ckpt = Checkpoint(args.model)
    print(json.dumps(dict(revision=ckpt.revision, tensor_count=len(ckpt.tensors), source=ckpt.inventory(),
                          schedule=ckpt.schedule, payload_bytes={n: ckpt.memory(n) for n in args.capacity}),
                     indent=2))
