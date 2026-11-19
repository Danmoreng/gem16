"""Test-only FP32 arithmetic on the source-order NVFP4 weights."""
import torch


def a8_activation(x, global_scale):
    group = x.float().reshape(*x.shape[:-1], -1, 16)
    local = (group.abs().amax(-1, keepdim=True) / (6 * global_scale)).clamp(max=448)
    effective = local.to(torch.float8_e4m3fn).float() * (global_scale * (6 / 448))
    code = torch.where(effective > 0, group / effective, 0).clamp(-448, 448).to(torch.float8_e4m3fn)
    return (code.float() * effective).reshape(x.shape)


def source_linear(activation, packed, scales):
    levels = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6], device=packed.device)
    codes = torch.cat((levels, -levels))
    rows = []
    for data, local in zip(packed.split(1024), scales.split(1024), strict=True):
        indices = torch.stack((data & 15, data >> 4), -1).long().view(data.shape[0], -1, 16)
        weight = (codes[indices] * local.unsqueeze(-1)).flatten(1)
        rows.append(activation @ weight.T)
    return torch.cat(rows, -1).bfloat16()
