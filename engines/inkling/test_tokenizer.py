"""Compare the native BPE and supported text chat turns against the pinned HF assets."""
import argparse
import json
from pathlib import Path
import random
import subprocess

from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment

from .run_text import tokenizer


class Generation(Extension):
    tags = {"generation"}

    def parse(self, parser):
        next(parser.stream)
        # Generation spans are metadata for assistants' loss masks. Their text is unchanged.
        return parser.parse_statements(("name:endgeneration",), drop_needle=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--binary", default="build/inkling-native/inkling-run")
    args = parser.parse_args()
    tok = tokenizer(args.checkpoint)
    env = ImmutableSandboxedEnvironment(extensions=[Generation])
    template = env.from_string((args.checkpoint / "chat_template.jinja").read_text())
    cases = ["", "  I'm… we've… DON'T\r\n\n StraßE \t ", "👩🏽‍💻 é 中文 १२३४५६ ١٢٣", "\x00 /\r\n  ",
             "a<|message_user|><|content_text|>b<|invalid|>c", "🧪" * 4096]
    rng = random.Random(4242)
    alphabet = "abc ABC 1234 汉字éÄßΩ𐐀./'—\r\t\n\u0301\u200d"
    cases += ["".join(rng.choices(alphabet, k=rng.randrange(1, 108))) for _ in range(300)]
    for effort in ("none", "minimal", "low", "medium", "high", "xhigh", "max"):
        cases.append({"reasoning_effort": effort, "messages": [
            {"role": "system", "content": "Résumé."}, {"role": "user", "content": "2+2?"},
            {"role": "assistant", "content": "4", "reasoning_content": "Add."}, {"role": "user", "content": "Und 3+3?"}]})
    cases.extend([{"messages":[{"role":"system","content":""}]},
                  {"messages":[{"role":"assistant","content":"","reasoning_content":"考える"}]}])
    run = subprocess.run([args.binary, "tokenize", args.checkpoint], text=True,
                         input="".join(json.dumps(case)+"\n" for case in cases), capture_output=True)
    if run.returncode:
        raise ValueError(run.stderr)
    for case, line in zip(cases, run.stdout.splitlines(), strict=True):
        text = case if isinstance(case, str) else template.render(**case)
        expected = tok.encode(text, add_special_tokens=False).ids
        if json.loads(line) != expected:
            raise AssertionError(repr(case)[:500])
    print(f"{len(cases)} native tokenizer/chat fixtures match HF IDs")


if __name__ == "__main__":
    main()
