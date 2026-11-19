"""Small teacher-forced check against a precision-matched PyTorch oracle (test only)."""
import argparse
import json
import subprocess

import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer
from transformers.models.qwen3_5.modeling_qwen3_5 import torch_recurrent_gated_delta_rule

from run import CHECKPOINT, ROOT
from w4a8_oracle import a8_activation, source_linear


def rms(x, weight):
    value = x.float()
    return (F.rms_norm(value, (value.shape[-1],), eps=1e-6) * (1 + weight.float())).bfloat16()


def reference(tensors, ids, precision="w4a4"):
    """Batched full-sequence algebra, reading source-order weights directly."""
    def get(name):
        return tensors.get_tensor(name).cuda()

    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device="cuda")
    boundaries = (levels[1:] + levels[:-1]) / 2

    def a4_activation(x, global_scale):
        # Independent nearest-even E2M1 rounding, group scale rounded to E4M3.
        group = x.float().reshape(len(ids), -1, 16)
        local = (group.abs().amax(-1, keepdim=True) / (6 * global_scale)).clamp(max=448)
        scale = local.to(torch.float8_e4m3fn).float() * global_scale
        magnitude = torch.where(scale > 0, group.abs() / scale, 0.0)
        ix = torch.bucketize(magnitude, boundaries)
        # Midpoint ties break towards the even code.
        ix += ((ix < 7) & (ix % 2 == 1) & (magnitude == boundaries[ix.clamp(max=6)])).long()
        return (levels[ix] * group.sign() * scale).flatten(1)

    def linear(x, name):
        if precision == "w4a4":
            activation = a4_activation(x, get(name + ".input_scale"))
        elif precision == "w4a8":
            activation = a8_activation(x, get(name + ".input_scale"))
        elif precision == "w4a16":
            activation = x.float()
        else:
            raise ValueError(precision)
        return source_linear(activation, get(name + ".weight"),
                             get(name + ".weight_scale").float() * get(name + ".weight_scale_2"))

    def route(residual, name):
        flat = residual.flatten(1).float()
        normalized = F.rms_norm(flat, (8192,), eps=1e-6)
        logits = F.linear(normalized, get(name + ".weight"), get(name + ".bias"))
        pre, post, mixing = logits.split([2, 2, 4], -1)
        mixing = mixing.reshape(-1, 2, 2)
        for _ in range(20):
            mixing = mixing.log_softmax(-1).log_softmax(-2)
        branch = (pre.sigmoid().bfloat16()[:, None] @ residual).squeeze(1)
        return branch, (2 * post.sigmoid()).bfloat16(), mixing.exp().bfloat16()

    def merge(residual, branch, post, mix):
        return mix @ residual + post.unsqueeze(-1) * branch.unsqueeze(1)

    def full_attention(x, name):
        q, gate = linear(x, name + ".q_proj").reshape(-1, 16, 512).chunk(2, -1)
        k = linear(x, name + ".k_proj").reshape(-1, 4, 256)
        v = linear(x, name + ".v_proj").reshape(-1, 4, 256)
        angles = torch.outer(torch.arange(len(ids), device="cuda"), frequencies)
        cos, sin = angles.cos()[:, None].bfloat16(), angles.sin()[:, None].bfloat16()

        def rotate(x):
            a, b, rest = x.split([32, 32, 192], -1)
            return torch.cat((a*cos - b*sin, b*cos + a*sin, rest), -1).transpose(0, 1)

        q = rotate(rms(q, get(name + ".q_norm.weight")))
        k = rotate(rms(k, get(name + ".k_norm.weight"))).repeat_interleave(4, 0)
        v = v.transpose(0, 1).repeat_interleave(4, 0)
        scores = q.float() @ k.float().transpose(-1, -2) / 16
        probs = scores.masked_fill(causal, -torch.inf).softmax(-1)
        context = (probs @ v.float()).bfloat16().transpose(0, 1) * gate.sigmoid()
        return linear(context.flatten(1), name + ".o_proj")

    def gdn(x, name):
        qkv = linear(x, name + ".in_proj_qkv")
        z = linear(x, name + ".in_proj_z").reshape(-1, 32, 128)
        a = F.linear(x, get(name + ".in_proj_a.weight"))
        beta = F.linear(x, get(name + ".in_proj_b.weight")).sigmoid()
        decay = -get(name + ".A_log").float().exp() * F.softplus(a.float() + get(name + ".dt_bias"))
        conv = F.conv1d(qkv.T.float()[None], get(name + ".conv1d.weight").float(),
                        padding=3, groups=8192)[0, :, :len(ids)].T
        q, k, v = F.silu(conv).bfloat16().split((2048, 2048, 4096), -1)

        def heads(x):
            return x.float().reshape(1, len(ids), 16, 128).repeat_interleave(2, dim=2)

        y, _ = torch_recurrent_gated_delta_rule(
            heads(q), heads(k), v.reshape(1, len(ids), 32, 128).float(),
            decay[None], beta[None], None, False, True)
        y = F.rms_norm(y[0].bfloat16().float(), (128,), eps=1e-6)
        gated = (y * get(name + ".norm.weight").float() * F.silu(z.float())).bfloat16()
        return linear(gated.flatten(1), name + ".out_proj")

    prefix = "model.language_model."
    x = tensors.get_tensor(prefix + "embed_tokens.weight")[ids].cuda()
    frequencies = 1 / (1e7 ** (torch.arange(32, device="cuda") / 32))
    causal = torch.ones((len(ids), len(ids)), device="cuda", dtype=torch.bool).triu(1)
    for i in [*range(28), *range(4, 32)]:
        name = prefix + f"layers.{i}."
        if i == 4:
            residual = x[:, None, :].expand(-1, 2, -1)
        routed = 4 <= i < 28
        if routed:
            branch, post, mix = route(residual, name + "mhc_attn")
        else:
            branch = x
        branch = rms(branch, get(name + "input_layernorm.weight"))
        branch = full_attention(branch, name+"self_attn") if i%4 == 3 else gdn(branch, name+"linear_attn")
        if routed:
            residual = merge(residual, branch, post, mix)
            branch, post, mix = route(residual, name+"mhc_ffn")
        else:
            x = x + branch
            branch = x
        branch = rms(branch, get(name+"post_attention_layernorm.weight"))
        gate = F.silu(linear(branch, name+"mlp.gate_proj"))
        mlp = linear(gate * linear(branch, name+"mlp.up_proj"), name+"mlp.down_proj")
        if routed:
            residual = merge(residual, mlp, post, mix)
            if i == 27:
                x = residual.mean(1)
        else:
            x = x + mlp
    return F.linear(rms(x, get(prefix+"norm.weight")), get("lm_head.weight")).float().cpu()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text")
    parser.add_argument("--precision", choices=["w4a4", "w4a8"], default="w4a8")
    parser.add_argument("--prefill-attention", choices=("reference", "fused"), default="reference")
    parser.add_argument("--prefill-projection", choices=("mixed", "scaled-fp16", "partial-fp16"), default="mixed")
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    tokenizer = Tokenizer.from_file(str(CHECKPOINT / "tokenizer.json"))
    ids = tokenizer.encode(args.text, add_special_tokens=False).ids
    if not 1 <= len(ids) <= 64:
        parser.error("expected 1 to 64 tokens")
    checkpoint = CHECKPOINT / "model.safetensors"
    positions = sorted({1, (len(ids)+1)//2, len(ids)})
    actual = {}
    for p in positions:
        raw = subprocess.check_output([ROOT/"build/sensenova/sensenova-validation",
                                       "--precision", args.precision,
                                       "--prefill-attention", args.prefill_attention,
                                       "--prefill-projection", args.prefill_projection, checkpoint, *map(str, ids[:p])])
        actual[p] = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).float()
    with safe_open(checkpoint, framework="pt", device="cpu") as f:
        expected = reference(f, ids, args.precision)
    rows = []
    for p in positions:
        a, b = actual[p], expected[p-1]
        rows.append(dict(position=p, native_argmax=int(a.argmax()), reference_argmax=int(b.argmax()),
                         cosine=float(F.cosine_similarity(a, b, dim=0)), max_abs=float((a-b).abs().max()),
                         top5_overlap=len(set(a.topk(5).indices.tolist()) & set(b.topk(5).indices.tolist()))))
    print(json.dumps(dict(input_ids=ids, positions=rows), indent=2))
    if not all(row["cosine"] > 0.995 and row["top5_overlap"] >= 3 for row in rows):
        raise SystemExit("logit comparison out of tolerance")


if __name__ == "__main__":
    main()
