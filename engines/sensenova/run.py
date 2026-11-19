"""Single-turn text entry point for the native SenseNova Preview executable."""
import argparse
import hashlib
import subprocess
from pathlib import Path

from tokenizers import Tokenizer
from jinja2.sandbox import ImmutableSandboxedEnvironment

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = ROOT / "models/checkpoints/sensenova-loop-9b-preview-nvfp4-8edc128"


def checked(path, digest, max_size):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > max_size:
        raise ValueError(f"Invalid input file {path}")
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError(f"Unexpected revision of {path.name}")
    return content


def encode_chat(checkpoint, prompt, thinking=False):
    raw = checked(checkpoint / "tokenizer.json",
                  "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523", 21_000_000)
    tokenizer = Tokenizer.from_buffer(raw)
    template = checked(checkpoint / "chat_template.jinja",
                       "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715", 16_384)
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    text = env.from_string(template.decode()).render(
        messages=[{"role": "user", "content": prompt}], add_generation_prompt=True,
        enable_thinking=thinking)
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    return tokenizer, ids


def add_inference_arguments(parser):
    group = parser.add_argument_group(
        "inference options",
        "The default is W4A4 CUTLASS prefill and W4A8 split-KV decode. "
        "Supplying any precision or kernel option selects the explicit configuration.",
    )
    group.add_argument("--precision", choices=("w4a4", "w4a8"))
    group.add_argument("--prefill-chunk", type=int, help="Prompt rows per layer visit")
    group.add_argument("--prefill-attention", choices=("reference", "fused"))
    group.add_argument("--prefill-projection", choices=("mixed", "scaled-fp16", "partial-fp16", "cutlass-fp4"))
    group.add_argument("--decode-attention", choices=("reference", "split-kv"))
    group.add_argument("--decode-precision", choices=("w4a8",))
    group.add_argument("--mtp-draft-tokens", type=int, choices=(0, 1, 2, 3))
    group.add_argument("--mtp-text-lookup", action="store_true",
                       help="Use exact text matches after the first neural proposal (requires D2 or D3)")


def inference_options(args):
    options = []
    for name in ("precision", "prefill_chunk", "prefill_attention", "prefill_projection",
                 "decode_attention", "decode_precision", "mtp_draft_tokens"):
        value = getattr(args, name)
        if value is not None:
            options.extend(("--" + name.replace("_", "-"), str(value)))
    if args.mtp_text_lookup:
        options.append("--mtp-text-lookup")
    return options


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--binary", type=Path, default=ROOT / "build/sensenova/sensenova-run")
    add_inference_arguments(parser)
    args = parser.parse_args()
    tokenizer, ids = encode_chat(args.checkpoint, args.prompt, args.thinking)
    if not 1 <= args.max_new_tokens <= 17519 - len(ids):
        parser.error("prompt and generation budget must fit in 17519 tokens")
    run = subprocess.run([args.binary, *inference_options(args), args.checkpoint / "model.safetensors",
                          str(args.max_new_tokens), *map(str, ids)], check=True,
                         stdout=subprocess.PIPE, text=True)
    print(tokenizer.decode([int(s) for s in run.stdout.split()], skip_special_tokens=True))


if __name__ == "__main__":
    main()
