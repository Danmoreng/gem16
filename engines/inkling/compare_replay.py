"""Compare a native teacher-forced logit stream to incremental compact INT8 inference."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from engines.inkling.compact import load_compact
from engines.inkling.session_oracle import Int8Cache


@torch.inference_mode()
def compare(checkpoint, ids_path, logits_path):
    ids = list(map(int, ids_path.read_text().split()))
    vocab = 200058
    if not ids or len(ids) > 1048576 or any(i < 0 or i >= vocab for i in ids):
        raise ValueError("invalid token sequence")
    if logits_path.stat().st_size != len(ids) * vocab * 4:
        raise ValueError("input logit file has the wrong size")
    native = np.memmap(logits_path, dtype="<f4", mode="r", shape=(len(ids), vocab))
    model = load_compact(checkpoint)
    cache = Int8Cache(config=model.config)
    results = []
    for pos, token in enumerate(ids):
        x = torch.tensor([[token]], device="cuda")
        ref = model(input_ids=x, cache=cache, use_cache=True).logits[0, 0].float()
        actual = torch.from_numpy(native[pos].copy()).to(ref.device)
        ref_log = ref.log_softmax(0)
        kl = (ref_log.exp() * (ref_log - actual.log_softmax(0))).sum()
        results.append(dict(position=pos, reference=int(ref.argmax()), native=int(actual.argmax()),
                            relative_l2=float((actual-ref).norm()/ref.norm()), kl=float(kl)))
    return dict(ids=ids, top1=sum(r['reference'] == r['native'] for r in results),
                mean_kl=sum(r['kl'] for r in results) / len(ids), positions=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "ids", "logits"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.checkpoint, args.ids, args.logits), allow_nan=False))
