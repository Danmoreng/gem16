"""Host-only checks for the standalone executable and the pinned compact checkpoint."""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile


def check(binary, model):
    def run(directory, capacity, expected, success=False):
        proc = subprocess.run([binary, "inspect", directory, str(capacity)], capture_output=True, text=True)
        if (proc.returncode == 0) != success or expected not in proc.stdout + proc.stderr:
            raise AssertionError((proc.returncode, proc.stdout, proc.stderr))

    for capacity, steps, ids, input_text, error in (
        (4, 1, ["-"], "", "empty Inkling prompt"),
        (4, 1, ["-"], "1x", "malformed prompt token ID"),
        (4, 1, ["-1"], None, "invalid Inkling token ID"),
        (4, 1, ["200058"], None, "invalid Inkling token ID"),
        (2, 2, ["1", "2"], None, "generation exceeds capacity"),
    ):
        proc = subprocess.run([binary, "generate", model, str(capacity), str(steps), *ids],
                              input=input_text, capture_output=True, text=True)
        if proc.returncode == 0 or error not in proc.stderr:
            raise AssertionError((proc.returncode, proc.stderr))

    run(model, 0, "capacity outside")
    run(model, 1048577, "capacity outside")
    run(model, 65_536, "visits=48 int8_kv_bytes=1193803776", success=True)
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        shutil.copyfile(model / "checkpoint.json", root / "checkpoint.json")
        for name in ("chat_template.jinja", "config.json", "generation_config.json"):
            shutil.copyfile(model / name, root / name)
        name = "layer-00.safetensors"
        (root / name).symlink_to(model / name)
        run(root, 1, "invalid file or size: " + name)
        (root / name).unlink()
        (root / name).write_bytes(b"truncated")
        run(root, 1, "invalid file or size: " + name)
        with (root / name).open("wb") as f:
            f.truncate((model / name).stat().st_size)
        run(root, 1, "SHA-256 mismatch: " + name)
        with (root / "checkpoint.json").open("r+b") as f:
            f.write(b"x")
        run(root, 1, "SHA-256 mismatch: checkpoint.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    check(args.binary, args.model)
