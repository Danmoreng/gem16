"""Time one warmed native session using a fixed file of IDs and fixed-length greedy output (including EOS)."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from tools.benchmark_server import TelemetrySampler


def measure(args):
    binary = args.binary.resolve()
    ids = args.ids.read_bytes()
    sampler = TelemetrySampler(0.1)
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,uuid,driver_version,memory.total",
                                   "--format=csv,noheader", "--id=0"], text=True).strip()
    sampler.start()
    try:
        run = subprocess.run([binary, "time", args.checkpoint, str(args.capacity), str(args.output),
                              str(args.repeats), *(["--fill-final"] if args.fill_final else [])], input=ids, stdout=subprocess.PIPE, check=True)
    finally:
        telemetry = sampler.stop()
    samples = [json.loads(line) for line in run.stdout.splitlines()]
    if len(samples) != args.repeats or any(s["ids"] != samples[0]["ids"] for s in samples):
        raise RuntimeError("incomplete or nondeterministic benchmark")
    return dict(commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                manifest_sha256=hashlib.sha256((args.checkpoint/"checkpoint.json").read_bytes()).hexdigest(),
                ids_sha256=hashlib.sha256(ids).hexdigest(), gpu=gpu, telemetry=telemetry,
                policy="warmed single-slot, reset for every sample, fixed greedy output including EOS",
                samples=samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("ids", type=Path)
    parser.add_argument("--binary", type=Path, default=Path("build/inkling-native/inkling-bench"))
    parser.add_argument("--capacity", type=int, default=65536)
    parser.add_argument("--output", type=int, default=8)
    parser.add_argument("--fill-final", action="store_true", help="consume the final output ID after timed generation")
    parser.add_argument("--repeats", type=int, default=3)
    print(json.dumps(measure(parser.parse_args()), indent=2, allow_nan=False))
