"""Run the fixed 16,384 + 1,135 Wikipedia workload with SenseNova's tokenizer."""
import argparse
import hashlib
import json
import struct
import subprocess
from pathlib import Path

from tokenizers import Tokenizer

from run import CHECKPOINT, ROOT, add_inference_arguments, checked, encode_chat, inference_options

PROMPT_SIZE = 16_384
OUTPUT_SIZE = 1_135


def wikipedia_prompt():
    document = json.loads(checked(
        ROOT / "benchmarks/prompts/wikipedia-summary-16k.json",
        "825ff6dcf2632184c4f70a152fe12e2d2a9c2697ab3f077f5369a049792d03e6", 400_000))
    gemma = Tokenizer.from_buffer(checked(
        ROOT / "models/checkpoints/unsloth-gemma-4-12b-it-NVFP4-b1f6497/tokenizer.json",
        "adbaa8175acf7609b4359724f40eff359ec4fac1a8647eeb99d4422be708e1cf", 33_000_000))
    text = gemma.decode(document["prompt"]["token_ids"], skip_special_tokens=False)
    user = "<bos><|turn>user\n"
    assistant = "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
    if not text.startswith(user + document["prompt"]["instruction"]) or not text.endswith(assistant):
        raise ValueError("Unexpected Gemma benchmark template")
    tok, full = encode_chat(CHECKPOINT, text[len(user):-len(assistant)])
    suffix = full[full.index(tok.token_to_id("<|im_end|>")):]
    ids = full[:PROMPT_SIZE - len(suffix)] + suffix
    digest = hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()
    if len(ids) != PROMPT_SIZE or digest != "20607854745aa86eb59ec33344f1f71ab211358672bd01926ef5878c7e2be3fb":
        raise ValueError("SenseNova benchmark input differs from the pinned 16K fixture")
    return tok, ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "build/sensenova/sensenova-run")
    add_inference_arguments(parser)
    args = parser.parse_args()
    tok, prompt = wikipedia_prompt()
    run = subprocess.run(
        [args.binary, *inference_options(args), "--fixed-output-benchmark", CHECKPOINT / "model.safetensors",
         str(OUTPUT_SIZE), *map(str, prompt)], check=True,
        stdout=subprocess.PIPE, text=True)
    ids = [int(s) for s in run.stdout.split()]
    if len(ids) != OUTPUT_SIZE or any(i in (248044, 248046) for i in ids):
        raise ValueError("Fixed-length generation emitted an unexpected length or EOS")
    print(tok.decode(ids, skip_special_tokens=False))


if __name__ == "__main__":
    main()
