"""Raw-text prompt entry point for the experimental, greedy native Inkling session."""
import argparse
import hashlib
import os
from pathlib import Path
import stat
import subprocess

from tokenizers import Tokenizer

TOKENIZER_SIZE = 26_178_678
TOKENIZER_SHA256 = "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6"


def tokenizer(root):
    directory = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fd = os.open("tokenizer.json", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        with os.fdopen(fd, "rb") as f:
            info = os.fstat(f.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size != TOKENIZER_SIZE:
                raise ValueError("invalid tokenizer file or size")
            data = f.read(TOKENIZER_SIZE)
    finally:
        os.close(directory)
    if hashlib.sha256(data).hexdigest() != TOKENIZER_SHA256:
        raise ValueError("unexpected tokenizer digest")
    return Tokenizer.from_buffer(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("prompt")
    parser.add_argument("--capacity", type=int, default=1024)
    parser.add_argument("--new-tokens", type=int, default=8)
    parser.add_argument("--binary", type=Path, default=Path(__file__).resolve().parents[2] /
                        "build/inkling-native/inkling-run")
    args = parser.parse_args()
    tok = tokenizer(args.checkpoint)
    ids = tok.encode(args.prompt, add_special_tokens=False).ids
    result = subprocess.run([args.binary, "generate", args.checkpoint, str(args.capacity),
                             str(args.new_tokens), "-"], input=" ".join(map(str, ids)),
                            stdout=subprocess.PIPE, text=True, check=True)
    generated = [int(line) for line in result.stdout.splitlines()]
    print(args.prompt + tok.decode(generated))


if __name__ == "__main__":
    main()
