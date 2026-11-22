"""Offline teacher-forced Mini reference: Transformers graph and checkpoint-format expert GEMMs.

The diagnostic streams one physical layer at a time. This is not a resident inference backend.
NVFP4 activation scale choice follows SGLang's routed_quant.cuh at 92e894ef (MAE 4/6).
"""

from safetensors import safe_open
import torch
from transformers import Inkling2LoopForCausalLM, Inkling2LoopTextConfig
from transformers.conversion_mapping import get_checkpoint_conversion_mapping, register_checkpoint_conversion_mapping


def blocked_scales(scale):
    # cuBLASLt 128-row by 4-scale-column atoms, with the low 5 row bits first.
    rows, cols = scale.shape
    padded = torch.zeros(((rows + 127) // 128 * 128, (cols + 3) // 4 * 4),
                         device=scale.device, dtype=torch.uint8)
    padded[:rows, :cols] = scale.contiguous().view(torch.uint8)
    return padded.view(-1, 4, 32, padded.size(1) // 4, 4).permute(0, 3, 2, 1, 4).contiguous().flatten().view(scale.dtype)


def pack_input(x, nvfp4):
    """Return packed codes, row-major block scales, row outer scales and decoded inner values."""
    block = 16 if nvfp4 else 32
    v = x.float().reshape(x.shape[0], -1, block)
    peak = v.abs().amax(-1, keepdim=True)
    if not nvfp4:
        exponent = torch.ceil(torch.log2(peak / 448)).clamp(-127, 127)
        scale = torch.exp2(exponent)
        fp8 = (v / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
        stored = (exponent.squeeze(-1) + 127).to(torch.uint8).view(torch.float8_e8m0fnu)
        return fp8.flatten(1), stored, 1.0, (fp8.float() * scale).flatten(1)

    row_peak = peak.amax(1, keepdim=True)
    max_f32 = torch.finfo(torch.float32).max
    # An explicit division preserves the source kernel's single rounding.
    encoder = torch.div(torch.full_like(row_peak, 1536.), row_peak).clamp_max(max_f32)
    outer = row_peak * (1.0 / 1536.0)
    def candidate(divisor):
        scale = (peak * (encoder * (1.0 / divisor))).clamp_max(448).to(torch.float8_e4m3fn).float()
        inverse = (scale * encoder.reciprocal()).reciprocal().clamp_max(max_f32)
        scaled = v * inverse
        mag = scaled.abs()
        # Round E2M1 ties to even. Lettered formats here refer to the source checkpoint.
        index = ((mag > .25).int() + (mag >= .75) + (mag > 1.25) + (mag >= 1.75)
                 + (mag > 2.5) + (mag >= 3.5) + (mag > 5.0))
        table = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.], device=v.device)
        inner = torch.copysign(table[index.long()], v) * scale
        error = (inner * outer - v).abs()
        while error.size(-1) > 1:
            error = error[..., ::2] + error[..., 1::2]
        bits = (index + 8 * v.signbit()).to(torch.uint8)
        return error, bits, inner, scale
    e6, b6, y6, s6 = candidate(6)
    e4, b4, y4, s4 = candidate(4)
    use4 = e4 < e6
    bits = torch.where(use4, b4, b6).flatten(1)
    code = (bits[:, ::2] | (bits[:, 1::2] << 4)).contiguous().view(torch.float4_e2m1fn_x2)
    return (code, torch.where(use4, s4, s6).squeeze(-1).to(torch.float8_e4m3fn),
            outer.reshape(-1, 1), torch.where(use4, y4, y6).flatten(1))


def matmul(x, native, expert, row_peak, override=None):
    codes, scales, _, inner = x
    weights, weight_scales, weight_outer = native
    if override is None:
        # Both A and B keep their NVFP4/MXFP8 checkpoint encoding through the GEMM.
        rows = codes.shape[0]
        padding = (-rows) % 16
        if padding:
            # Pad bytes so low-bit dtypes need no generic torch arithmetic.
            pad = torch.zeros(padding, codes.shape[1], dtype=torch.uint8, device=codes.device)
            codes = torch.cat((codes.view(torch.uint8), pad)).view(codes.dtype)
        raw = torch._scaled_mm(codes, weights[expert].T, blocked_scales(scales), weight_scales[expert],
                               out_dtype=torch.bfloat16)[:rows]
    else:
        raw = torch.nn.functional.linear(inner.bfloat16(), override[expert].to(inner.device))
    if weight_outer is None:
        return raw.float()
    weight_peak, inverse_denominator = weight_outer
    return raw.float() * ((row_peak * weight_peak[expert]) * inverse_denominator)


class ReferenceExperts(torch.nn.Module):
    def __init__(self, ckpt, layer):
        super().__init__()
        self.ckpt = ckpt
        self.layer = layer
        self.capture = None
        self.capture_layer = None
        self.override = None
        self.visit = 0

    def source(self, tensors, family):
        name = f"model.llm.layers.{self.layer}.mlp.experts.{family}_weight"
        nvfp4 = self.layer < 20
        dtype = torch.float4_e2m1fn_x2 if nvfp4 else torch.float8_e4m3fn
        weight = tensors.get_tensor(name).view(dtype).cuda()
        scales = tensors.get_tensor(name + "_scale").cuda()
        if not nvfp4:
            scales = scales.view(torch.float8_e8m0fnu)
        blocked = [blocked_scales(s) for s in scales]
        factor = None
        if nvfp4:
            denominator = tensors.get_tensor(name + "_outer_scale_denominator").cuda()
            factor = (tensors.get_tensor(name + "_amax").cuda(), (1536. * denominator).reciprocal())
        return weight, blocked, factor

    def operands(self):
        with safe_open(self.ckpt.shard, framework="pt", device="cpu") as f:
            return self.source(f, "w13"), self.source(f, "w2")

    def forward(self, x, ids, weights):
        nvfp4 = self.layer < 20
        native_gate, native_down = self.operands()
        ids_cpu = ids.cpu()
        packed = pack_input(x, nvfp4)
        # Gather by token using uint8 views for torch dtypes lacking index_select.
        code, scale, outer, inner = packed
        peaks = x.float().abs().amax(dim=1, keepdim=True) if nvfp4 else None
        result = torch.empty((*ids.shape, x.shape[-1]), device=x.device, dtype=torch.float32)
        routed = (torch.empty((*ids.shape, 1152), device=x.device, dtype=torch.float32)
                  if self.capture_layer is not None else None)
        for expert in ids_cpu.unique().tolist():
            row, slot = (ids_cpu == expert).nonzero(as_tuple=True)
            row, slot = row.to(x.device), slot.to(x.device)
            xq = (code.view(torch.uint8)[row].view(code.dtype), scale.view(torch.uint8)[row].view(scale.dtype),
                  outer[row] if nvfp4 else outer, inner[row])
            gate_override, down_override = self.override if self.override is not None else (None, None)
            gate_up = matmul(xq, native_gate, expert, peaks[row] if nvfp4 else None, gate_override).bfloat16().float()
            gate, up = gate_up[:, ::2], gate_up[:, 1::2]
            activated = (4 * torch.tanh(gate / 4) * torch.sigmoid(gate) * (25 * torch.tanh(up / 25))
                         * weights[row, slot, None]).bfloat16()
            hq = pack_input(activated, nvfp4)
            if routed is not None:
                routed[row, slot] = hq[3] * hq[2]
            if self.capture is not None:
                self.capture(self.layer, self.visit, expert, xq[3] * xq[2], hq[3] * hq[2])
            down_peak = activated.float().abs().amax(dim=1, keepdim=True) if nvfp4 else None
            result[row, slot] = matmul(hq, native_down, expert, down_peak, down_override)
        if routed is not None:
            self.capture_layer(self.layer, self.visit, ids_cpu, inner * outer, routed.flatten(0, 1))
        self.visit += 1
        return result.sum(1).to(x.dtype)


class TeacherModel(Inkling2LoopForCausalLM):
    def __init__(self, config):
        super().__init__(config)
        for layer in self.model.layers:
            layer.mlp.experts = torch.nn.Identity()


def load_text(config, dense):
    # Apply upstream conversion once at the root of this text-only subclass.
    name = "inkling2_loop_text"
    register_checkpoint_conversion_mapping(name, get_checkpoint_conversion_mapping(name), overwrite=True)
    model, info = TeacherModel.from_pretrained(None, state_dict=dense, config=Inkling2LoopTextConfig(**config),
                                               attn_implementation="eager", dtype=torch.bfloat16,
                                               output_loading_info=True)
    if any(info.values()):
        raise ValueError(f"incomplete text model load: {info}")
    return model.eval().cuda()


def load_teacher(ckpt):
    with safe_open(ckpt.shard, framework="pt", device="cpu") as f:
        dense = {k: f.get_tensor(k) for k in f.keys() if k.startswith("model.llm.") and ".mlp.experts." not in k}
        model = load_text(ckpt.config, dense)
    for i, layer in enumerate(model.model.layers):
        layer.mlp.experts = ReferenceExperts(ckpt, i)
    return model
