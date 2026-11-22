"""Run uniform-K3 offline encode/decode on a complete, real Mini expert.

The identity Hessian and deterministic Gaussian probes exercise format and matrix
geometry before activation calibration. All temporary matrices live in RAM scratch.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from engines.inkling.checkpoint import Checkpoint
from tools.experiment_scratch import experiment_scratch
from tools.gem16_compile.trellis35 import finalize_hessian, regularize_weight
from tools.gem16_compile.trellis35_artifact import NativeTools, decode_payload_matrix, sha256_file
from tools.gem16_compile.trellis35_quant import reconstruct_matrix


def relative_l2(actual, reference):
    error = np.linalg.norm(actual - reference) / np.linalg.norm(reference)
    if not np.isfinite(error):
        raise ValueError("invalid projection error")
    return float(error)


def expert_output(hidden, gate_up, down):
    gate, up = np.split(hidden @ gate_up, 2, axis=-1)
    sigmoid = np.exp(-np.logaddexp(0.0, -gate))
    activation = (4.0 * np.tanh(gate / 4.0)) * sigmoid * (25.0 * np.tanh(up / 25.0))
    return activation @ down


def pilot(checkpoint, layer, expert, tools, scratch):
    gate, up, down = checkpoint.expert(layer, expert)
    source = {"gate_up": np.concatenate((gate, up)).T, "down": down.T}
    reconstructed = {}
    report = {}
    for family, matrix in source.items():
        inputs, outputs = matrix.shape
        domain = f"inkling2-mini:{layer}:{expert}:{family}"
        hessian = finalize_hessian(np.eye(inputs), 1, seed=0, domain=domain)
        regularized = regularize_weight(matrix, hessian.input_signs, seed=0, domain=domain)
        candidate = tools.compile_candidate(regularized, hessian, 3, scratch / family)
        decoded = decode_payload_matrix(candidate.payload_path.read_bytes(), 3, inputs, outputs)
        restored = reconstruct_matrix(decoded, np.fromfile(candidate.suh_path, "<f2"),
                                      np.fromfile(candidate.svh_path, "<f2"))
        reconstructed[family] = restored
        report[family] = dict(shape=list(matrix.shape), payload_bytes=candidate.payload_bytes,
                              payload_sha256=candidate.payload_sha256, weight_relative_l2=relative_l2(restored, matrix))
    hidden = np.random.default_rng(42).standard_normal((32, gate.shape[1]))
    expected = expert_output(hidden, source["gate_up"], source["down"])
    actual = expert_output(hidden, reconstructed["gate_up"], reconstructed["down"])
    return dict(layer=layer, expert=expert, matrices=report, probe_count=len(hidden),
                output_relative_l2=relative_l2(actual, expected),
                output_cosine=float(np.vdot(expected, actual) / (np.linalg.norm(expected)*np.linalg.norm(actual))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--bin-dir", required=True, type=Path)
    parser.add_argument("--layers", nargs="+", type=int, default=[0, 20])
    parser.add_argument("--expert", type=int, default=0)
    args = parser.parse_args()
    ckpt = Checkpoint(args.model)
    native = NativeTools(args.bin_dir / "gem16-trellis35-quantize", args.bin_dir / "gem16-trellis35-ldlq")
    results = []
    with experiment_scratch("inkling-k3-expert", expected_gib=2) as scratch:
        for layer in args.layers:
            results.append(pilot(ckpt, layer, args.expert, native, scratch))
    print(json.dumps(dict(source_revision=ckpt.revision, rate_bits=3, calibration="diagnostic_identity_hessian",
                          probes="numpy_seed42_gaussian_f64_unit_route_weight",
                          encoder_sha256=sha256_file(native.quantize), ldlq_sha256=sha256_file(native.ldlq),
                          results=results), indent=2))
