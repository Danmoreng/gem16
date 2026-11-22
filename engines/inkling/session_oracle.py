"""Capture whole-prompt and incremental compact-reference logits for native session tests."""
import argparse
import json
from pathlib import Path

import torch
from transformers import DynamicCache

from engines.inkling.compact import load_compact


def pack(values):
    groups = values.float().unflatten(-1, (-1, 64))
    peak = groups.abs().amax(-1, keepdim=True)
    # Empty groups use one. Every nonempty group has a positive binary16 scale.
    scale = torch.where(peak == 0, 1., (peak / 127).clamp_min(2**-24)).half()
    codes = (groups / scale.float()).round().clamp(-127, 127).to(torch.int8)
    return torch.cat((codes.view(torch.uint8), scale.view(torch.uint8)), dim=-1).flatten(-2)


def unpack(packed, dtype):
    groups = packed.unflatten(-1, (-1, 66))
    scale = groups[..., 64:].contiguous().view(torch.float16).float()
    return (groups[..., :64].view(torch.int8).float() * scale).flatten(-2).to(dtype)


class Int8Cache(DynamicCache):
    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        keys, values = super().update(pack(key_states), pack(value_states), layer_idx, *args, **kwargs)
        return unpack(keys, key_states.dtype), unpack(values, value_states.dtype)


@torch.inference_mode()
def capture(root, dest):
    model = load_compact(root)
    dest.mkdir(parents=True, exist_ok=True)
    ids = [371, 151451, 149879, 151194, 149884, 152717, 13, 371]
    x = torch.tensor([ids], device="cuda")

    def save(name, values):
        values.float().contiguous().cpu().numpy().tofile(dest / (name + ".f32"))

    def roundtrip(_module, _args, output):
        return unpack(pack(output), output.dtype)

    stateless = model(input_ids=x, use_cache=False).logits[0]
    save("stateless", stateless)
    hooks = [proj.register_forward_hook(roundtrip)
             for layer in model.model.layers for proj in (layer.self_attn.k_proj, layer.self_attn.v_proj)]
    try:
        batch = model(input_ids=x, use_cache=False).logits[0]
    finally:
        for hook in hooks:
            hook.remove()
    save("batch-int8", batch)

    visits = []

    def record(_module, _inputs, output):
        visits.append(output.detach().float().cpu())

    hooks = [layer.register_forward_hook(record) for layer in model.model.layers]
    try:
        cache = Int8Cache(config=model.config)
        incremental = torch.cat([model(input_ids=x[:, i:i+1], cache=cache, use_cache=True).logits[0]
                                 for i in range(len(ids))])
    finally:
        for hook in hooks:
            hook.remove()
    save("int8", incremental)
    save("visits", torch.stack(visits).reshape(len(ids), 48, -1).transpose(0, 1))

    def relative(actual, expected):
        return float((actual - expected).norm() / expected.norm())

    result = dict(ids=ids, shape=list(batch.shape), stateless_top=stateless.argmax(-1).tolist(),
                  int8_top=incremental.argmax(-1).tolist(), batch_int8_top=batch.argmax(-1).tolist(),
                  incremental_vs_batch_l2=relative(incremental, batch),
                  incremental_vs_stateless_l2=relative(incremental, stateless),
                  batch_int8_vs_stateless_l2=relative(batch, stateless))
    report = json.dumps(result)
    print(report)
    (dest / "reference.json").write_text(report + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    capture(**vars(parser.parse_args()))
