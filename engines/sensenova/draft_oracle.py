"""Check a native --draft-trace against an offline CPU BF16 draft forward."""
import argparse
import json
import struct
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open


WIDTHS = {
    "target_raw": 4096, "target_norm": 4096, "pair": 8192, "fc": 4096,
    "query_gate": 8192, "query": 4096, "key_projection": 1024, "key": 1024,
    "value": 1024, "context": 4096, "draft_norm": 4096, "logits": 248320,
}
HEADER = struct.Struct("<7i")
EOS = [248044, 248046]


def read_trace(path):
    with path.open("rb") as stream:
        for _ in range(6):
            header = stream.read(HEADER.size)
            if not header:
                break
            if len(header) != HEADER.size:
                raise ValueError("Incomplete draft trace header")
            ids = HEADER.unpack(header)
            tensors = {}
            for name, count in WIDTHS.items():
                words = np.frombuffer(stream.read(2 * count), dtype="<u2").copy()
                if words.size != count:
                    raise ValueError(f"Incomplete draft trace at position {ids[3]}")
                tensors[name] = torch.from_numpy(words).view(torch.bfloat16)
            yield ids, tensors
        if stream.read(1):
            raise ValueError("Unexpected data after the third proposal")


def rms(x, weight):
    x = x.float()
    return (x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-6) *
            (1 + weight.float())).bfloat16()


def rope(tensor, position):
    # For text, all mRoPE axes contain the same position.
    theta = position * torch.pow(1e7, -torch.arange(32, dtype=torch.float32) / 32)
    x, y = tensor[:, :32], tensor[:, 32:64]
    c, s = theta.cos().bfloat16(), theta.sin().bfloat16()
    return torch.cat((x * c - y * s, y * c + x * s, tensor[:, 64:]), dim=-1)


def mat(weight, vector):
    return torch.mv(weight, vector.float()).bfloat16()


def check(path, checkpoint):
    records = list(read_trace(path))
    if len(records) not in (5, 6):
        raise ValueError("Expected a draft trace through the second or third proposal")
    with safe_open(checkpoint, framework="pt", device="cpu") as weights:
        embedding = weights.get_slice("model.language_model.embed_tokens.weight")
        target_norm = weights.get_tensor("model.language_model.norm.weight")
        head = weights.get_slice("lm_head.weight")
        draft = {name.removeprefix("mtp."): weights.get_tensor(name).float()
                 for name in weights.keys() if name.startswith("mtp.")}

        def layer(name):
            return draft["layers.0." + name + ".weight"]

        keys, values, hidden_rows = [], [], []
        maximum_error = {}

        def compare(name, ref, got, limit=0.015):
            ref, got = ref.reshape(-1).float(), got.reshape(-1).float()
            error = float((got - ref).norm() / ref.norm().clamp_min(1e-10))
            if not np.isfinite(error) or error > limit:
                raise ValueError(f"Draft {name} relative L2 {error:.6g} at position {position}")
            maximum_error[name] = max(maximum_error.get(name, 0), error)

        for row, (header, observed) in enumerate(records):
            target_id, target_next, draft_id, position, cache_begin, cache_end, winner = header
            if position != row or cache_begin != 0 or cache_end != position:
                raise ValueError("Draft RoPE or cache alignment differs")
            if row < 3 and draft_id != records[row + 1][0][0]:
                raise ValueError("Prompt did not pair each hidden with the next known input ID")
            if row == 3 and draft_id != target_next:
                raise ValueError("Final prompt hidden did not pair with the first generated ID")
            if row >= 4 and (target_id != -1 or draft_id != records[row - 1][0][-1]):
                raise ValueError("Recursive proposal did not use the previous proposal ID and draft hidden")
            if row < 4:
                compare("target_norm", rms(observed["target_raw"], target_norm), observed["target_norm"])
                previous_hidden = observed["target_norm"]
            else:
                previous_hidden = hidden_rows[-1]

            pair = torch.cat((rms(embedding[draft_id], draft["pre_fc_norm_embedding.weight"]),
                              rms(previous_hidden, draft["pre_fc_norm_hidden.weight"])))
            fc = mat(draft["fc.weight"], pair)
            normalized = rms(fc, layer("input_layernorm"))
            qg = mat(layer("self_attn.q_proj"), normalized).view(16, 512)
            q, gate = qg[:, :256], qg[:, 256:]
            q = rope(rms(q, layer("self_attn.q_norm")), position)
            raw_k = mat(layer("self_attn.k_proj"), normalized).view(4, 256)
            k = rope(rms(raw_k, layer("self_attn.k_norm")), position)
            v = mat(layer("self_attn.v_proj"), normalized).view(4, 256)
            keys.append(k.float().repeat_interleave(4, dim=0))
            values.append(v.float().repeat_interleave(4, dim=0))
            scores = (torch.stack(keys) * q.float()).sum(dim=-1) / 16
            context = (torch.stack(values) * scores.softmax(dim=0).unsqueeze(-1)).sum(dim=0)
            context = context.bfloat16() * gate.float().sigmoid().bfloat16()
            state = fc + mat(layer("self_attn.o_proj"), context.reshape(-1))
            ff = rms(state, layer("post_attention_layernorm"))
            active = torch.nn.functional.silu(mat(layer("mlp.gate_proj"), ff).float()).bfloat16()
            up = active * mat(layer("mlp.up_proj"), ff)
            result = rms(state + mat(layer("mlp.down_proj"), up), draft["norm.weight"])
            hidden_rows.append(result)
            for name, ref in {
                "pair": pair, "fc": fc, "query_gate": qg, "query": q,
                "key_projection": raw_k, "key": k, "value": v,
                "context": context, "draft_norm": result,
            }.items():
                compare(name, ref, observed[name])

        logits = []
        stacked = torch.stack(hidden_rows).float()
        for offset in range(0, WIDTHS["logits"], 4096):
            logits.append((stacked @ head[offset:offset + 4096].float().T).bfloat16())
        for position, (ref, (header, observed)) in enumerate(zip(torch.cat(logits, dim=1), records)):
            compare("logits", ref, observed["logits"])
            greedy = ref.float().clone()
            greedy[EOS] = -torch.inf
            top = torch.argsort(greedy, descending=True, stable=True)[:5].tolist()
            if top[0] != header[-1]:
                raise ValueError(f"Draft greedy winner differs at position {position}: {top} vs {header[-1]}")
            actual = observed["logits"].float()
            actual[EOS] = -torch.inf
            top_two = torch.topk(actual, 2).values
            print(json.dumps(dict(zip(
                ("target_id", "target_next", "draft_id", "rope_position", "cache_begin", "cache_end", "winner"),
                header)) | {"oracle_top5": top, "native_top1_top2_margin": float(top_two[0] - top_two[1])}))
        print(json.dumps({"max_relative_l2": maximum_error}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    check(args.trace, args.checkpoint)


if __name__ == "__main__":
    main()
