"""Generate exact-length chat prompts and score retrieval and a Python repair independently."""
import argparse
import ast
import json
from pathlib import Path

from .run_text import tokenizer


NAMES = ("BRAMBLE", "ORCHID", "LARCH")
VALUES = (17329, 84671, 39581)
QUESTION = (
    "Read the ledger above. Return one JSON object with integer fields BRAMBLE, ORCHID and LARCH "
    "containing their release numbers. Include a fourth string field named fix giving the corrected Python "
    "return statement for this function. It must wrap index i into a nonempty ring of length n, even for "
    "negative i. The broken implementation is: def slot(i, n): return i // n. Do not include Markdown."
)


def prompt(tok, length):
    # Literal rendering of the pinned text-only, single-user, reasoning_effort=none template.
    header = "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>"
    content = "This release ledger contains unrelated project records and three named release records.\n"
    encode = lambda text: tok.encode(text, add_special_tokens=False).ids
    sequence = 0
    for index, end in enumerate((length // 12, length // 2, length * 11 // 12, length - 190)):
        used = len(encode(header + content))
        lines = []
        while used + 65 < end:
            number = (sequence * 2654435761 + 104729) % 1000003
            line = f"record {sequence}: project P{number}, package revision {(number * 439) % 99991}, checks passed.\n"
            lines.append(line)
            sequence += 1
            used += len(encode(line))
        content += "".join(lines)
        if index < 3:
            content += f"Official release number for {NAMES[index]} = {VALUES[index]}.\n"
    tail = "\n" + QUESTION + "<|end_message|>"
    padding = 1 + length - len(encode(header + content + " x" + tail))
    if padding < 0:
        raise ValueError("context too small for the probe")
    text = header + content + " x" * padding + tail
    ids = encode(text)
    if len(ids) != length:
        raise ValueError(f"tokenizer boundary changed: wanted {length}, got {len(ids)}")
    return ids


def score(tok, ids):
    try:
        stop = ids.index(200006)
    except ValueError:
        stop = len(ids)
    content, active = [], False
    for token in ids[:stop]:
        if token >= 199998:
            active = token == 200004
        elif active:
            content.append(token)
    raw = tok.decode(content)
    try:
        answer = json.loads(raw)
    except ValueError:
        answer = {}
    if not isinstance(answer, dict):
        answer = {}
    retrieval = {name: type(answer.get(name)) is int and answer[name] == value for name, value in zip(NAMES, VALUES)}
    # Check the requested one-statement repair without executing model output.
    try:
        statement, = ast.parse(answer.get("fix", "")).body
        correct = ast.dump(statement) == ast.dump(ast.parse("return i % n").body[0])
    except (SyntaxError, ValueError, TypeError):
        correct = False
    return dict(output_to_eos=stop, eos=stop < len(ids), answer=raw,
                retrieval=retrieval, canonical_repair=correct, passed=all(retrieval.values()) and correct)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prompt-length", type=int)
    group.add_argument("--score-benchmark", type=Path)
    args = parser.parse_args()
    tok = tokenizer(args.checkpoint)
    if args.prompt_length is not None:
        print(*prompt(tok, args.prompt_length))
    else:
        sample = json.loads(args.score_benchmark.read_text())["samples"][0]
        print(json.dumps(score(tok, sample["ids"]), indent=2))
