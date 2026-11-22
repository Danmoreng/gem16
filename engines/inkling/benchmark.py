"""Time one warmed native session using a fixed file of IDs and fixed-length greedy output (including EOS)."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import subprocess

from tools.benchmark_server import TelemetrySampler, percentile


def measure(args):
    binary = args.binary.resolve()
    warmup = getattr(args, "warmup_prompt", 0)
    ids = args.ids.read_bytes()
    sampler = TelemetrySampler(0.1)
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,uuid,driver_version,memory.total",
                                   "--format=csv,noheader", "--id=0"], text=True).strip()
    power_limit = subprocess.check_output(["nvidia-smi", "--query-gpu=enforced.power.limit", "--format=csv,noheader",
                                           "--id=0"], text=True).strip()
    # The working branch and build target may advance while a physical fill is
    # running. Execute the same open inode whose digest we record at admission.
    checkout = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    manifest = hashlib.sha256((args.checkpoint / "checkpoint.json").read_bytes()).hexdigest()
    with binary.open("rb") as executable:
        digest = hashlib.sha256(executable.read()).hexdigest()
        fd = executable.fileno()
        sampler.start()
        try:
            run = subprocess.run([binary, "time", args.checkpoint, str(args.capacity), str(args.output),
                                  str(args.repeats), *(["--fill-final"] if args.fill_final else []),
                                  *(["--tensor-prefill"] if args.tensor_prefill else []),
                                  *(["--direct-k3-decode"] if getattr(args, "direct_k3_decode", False) else []),
                                  *(["--progress"] if args.progress else []),
                                  *(["--warmup-prompt", str(warmup)] if warmup else [])],
                                 executable=f"/proc/self/fd/{fd}", pass_fds=(fd,),
                                 input=ids, stdout=subprocess.PIPE, check=True)
        finally:
            telemetry = sampler.stop()
    samples = [json.loads(line) for line in run.stdout.splitlines()]
    if len(samples) != args.repeats or any(s["ids"] != samples[0]["ids"] for s in samples):
        raise RuntimeError("incomplete or nondeterministic benchmark")
    for sample in samples:
        # Older benchmark binaries did not report individual token times.
        intervals = sample.get("decode_token_ms")
        if intervals is not None:
            if len(intervals) != args.output - 1:
                raise RuntimeError("incomplete decode timing")
            if intervals:
                sample["decode_token_median_ms"] = median(intervals)
                sample["decode_token_p95_ms"] = percentile(intervals, 0.95)
    return dict(checkout_at_start=checkout, binary_sha256=digest, manifest_sha256=manifest,
                ids_sha256=hashlib.sha256(ids).hexdigest(), gpu=gpu, gpu_power_limit=power_limit, telemetry=telemetry,
                policy="warmed single-slot, reset for every sample, fixed greedy output including EOS",
                samples=samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("ids", type=Path)
    parser.add_argument("--binary", type=Path, default=Path("build/inkling-native/inkling-bench"))
    parser.add_argument("--capacity", type=int, default=65536)
    parser.add_argument("--output", type=int, default=8)
    parser.add_argument("--tensor-prefill", action="store_true", help="K3 contraction in the rotated FP16 basis")
    parser.add_argument("--direct-k3-decode", action="store_true", help="experimental direct K3 contraction in decode")
    parser.add_argument("--progress", action="store_true", help="report synchronized microbatch progress on stderr")
    parser.add_argument("--fill-final", action="store_true", help="consume the final output ID after timed generation")
    parser.add_argument("--warmup-prompt", type=int, default=0,
                        help="prime the session with this many prompt IDs and at most four generated IDs")
    parser.add_argument("--repeats", type=int, default=3)
    print(json.dumps(measure(parser.parse_args()), indent=2, allow_nan=False))
