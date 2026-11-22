"""Freeze compact-replay inputs and intermediate outputs for the native RTX tests."""
import argparse
from pathlib import Path

import torch

from engines.inkling.compact import load_compact
from engines.inkling.reference_experts import matmul, pack_input


@torch.inference_mode()
def capture(root, dest):
    model = load_compact(root)
    dest.mkdir(parents=True, exist_ok=True)

    def save(name, value):
        value.detach().float().cpu().contiguous().numpy().tofile(dest / (name + ".f32"))

    def capture_block(layer_id):
        layer = model.model.layers[layer_id]
        expert = layer.mlp.experts
        nv = layer_id < 20

        def hook(_, args, result):
            x, ids, weights = args
            # Last prompt token only, at the first visit to this physical layer.
            x, ids, weights = x[-1:], ids[-1], weights[-1]
            prefix = f"layer-{layer_id}-"
            save(prefix+"x", x)
            save(prefix+"ids", ids)
            save(prefix+"weights", weights)
            save(prefix+"out", result[-1])
            save(prefix+"q", layer.self_attn.q_proj.linear(x))
            packed = pack_input(x, nv)
            gate, down = expert.operands()
            gates, acts, outputs = [], [], []
            for idx, weight in zip(ids.tolist(), weights):
                g = matmul(packed, gate, idx, x.float().abs().amax(), expert.override[0]).bfloat16().float()
                a, b = g[:, ::2], g[:, 1::2]
                h = (4*a.div(4).tanh()*a.sigmoid()*(25*b.div(25).tanh())*weight).bfloat16()
                y = matmul(pack_input(h, nv), down, idx, h.float().abs().amax(), expert.override[1])
                gates.append(torch.cat((a,b), dim=1))
                acts.append(h)
                outputs.append(y)
            save(prefix+"gate", torch.cat(gates))
            save(prefix+"activated", torch.cat(acts))
            save(prefix+"down", torch.cat(outputs))
            handle.remove()

        handle = expert.register_forward_hook(hook)

    for i in (6,20):
        capture_block(i)
    ids = torch.tensor([[371,151451,149879,151194,149884]], device="cuda")
    logits = model(input_ids=ids,use_cache=False).logits
    save("prompt-logits", logits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    capture(**vars(parser.parse_args()))
