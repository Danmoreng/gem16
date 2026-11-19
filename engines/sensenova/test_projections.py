"""Test all 200 matrices against CUTLASS W4A4 or a source-order W4A8 oracle."""
import argparse
import json
import subprocess

import torch
from safetensors import safe_open
from vllm import _custom_ops as ops
from vllm.model_executor.layers.quantization.utils.nvfp4_utils import swizzle_blockscale

from run import CHECKPOINT, ROOT
from w4a8_oracle import a8_activation, source_linear


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--precision", choices=["w4a4", "w4a8"], default="w4a8")
    mode = parser.parse_args().precision
    torch.set_float32_matmul_precision("highest")
    path = CHECKPOINT / "model.safetensors"
    data = subprocess.check_output([ROOT / "build/sensenova/sensenova-validation", "--precision", mode, path, "--projections"])
    samples = torch.frombuffer(bytearray(data), dtype=torch.bfloat16)
    offset = 0
    results = []
    with safe_open(path, framework="pt", device="cpu") as source:
        for layer in range(32):
            keys = ["mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
            if layer % 4 == 3:
                keys.extend(f"self_attn.{p}_proj" for p in ("q", "k", "v", "o"))
            else:
                keys.extend(f"linear_attn.{p}" for p in ("in_proj_qkv", "in_proj_z", "out_proj"))
            for key in keys:
                base = f"model.language_model.layers.{layer}.{key}."

                def get(name):
                    return source.get_tensor(base + name).cuda()

                weight = get("weight")
                rows, packed_cols = weight.shape
                cols = packed_cols * 2
                x = samples[offset:offset + cols].cuda()[None]
                offset += cols
                y = samples[offset:offset + rows].cuda()
                offset += rows
                global_scale = get("input_scale")
                if mode == "w4a8":
                    expected = source_linear(a8_activation(x, global_scale), weight,
                                             get("weight_scale").float() * get("weight_scale_2"))[0]
                else:
                    qx, sx = ops.scaled_fp4_quant(x, 1 / global_scale)
                    expected = ops.cutlass_scaled_fp4_mm(
                        qx, weight, sx, swizzle_blockscale(get("weight_scale")),
                        global_scale * get("weight_scale_2"), torch.bfloat16)[0]
                relative_error = (y.float() - expected.float()).norm() / expected.float().norm()
                results.append(dict(name=base.rstrip("."), relative_l2=float(relative_error),
                                    fraction_equal=float((y == expected).float().mean())))
    print(json.dumps(results, indent=2))
    if offset != len(samples) or len(results) != 200 or not all(r["relative_l2"] < 0.001 for r in results):
        raise SystemExit("native projection check failed")


if __name__ == "__main__":
    main()
