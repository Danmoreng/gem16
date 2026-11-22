import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from engines.inkling.build_k3 import FORMAT, bounded_hash, fp8_rows
from engines.inkling.checkpoint import LOCK, SHARD
from engines.inkling.compact import Decoder, validate_files
from tools.gem16_compile.quantize_fp8 import quantize_bf16_row
from tools.gem16_compile.trellis35_artifact import decode_payload_matrix
from tools.gem16_compile.trellis35_quant import reconstruct_matrix


class CompactTest(unittest.TestCase):
    def test_k3_tile_boundaries_and_rotations(self):
        rng = np.random.default_rng(1234)
        r, c = 256, 384
        codes = rng.integers(256, size=r*c*3//8, dtype=np.uint8)
        suh, svh = (rng.normal(size=n).astype(np.float16) for n in (r, c))
        oracle = reconstruct_matrix(decode_payload_matrix(codes.tobytes(), 3, r, c), suh, svh).T
        actual = Decoder("cpu").restore(*map(torch.from_numpy, (codes, suh, svh)))
        np.testing.assert_allclose(actual.numpy(), oracle.astype(np.float32), atol=1e-6, rtol=1e-6)

    def test_fp8_rows_use_published_scale_and_rounding_contract(self):
        rows = torch.randn(7, 256, generator=torch.Generator().manual_seed(123)).bfloat16()
        rows[0].zero_()
        codes, scales = fp8_rows(rows)
        for i, row in enumerate(rows):
            oracle = quantize_bf16_row(row.view(torch.uint16).numpy().astype("<u2").tobytes())
            self.assertEqual(codes[i].view(torch.uint8).numpy().tobytes(), oracle.weight_bytes)
            self.assertEqual(int(scales[i].view(torch.uint16).item()), oracle.scale_bits)

    def test_bound_regular_files(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/"codes"
            p.write_bytes(b"123")
            self.assertEqual(bounded_hash(p, 3), hashlib.sha256(b"123").hexdigest())
            with self.assertRaises(ValueError):
                bounded_hash(p, 2)
            with self.assertRaises(ValueError):
                bounded_hash(p, 3, "x")
            link = Path(tmp)/"link"
            link.symlink_to(p)
            with self.assertRaises(ValueError):
                bounded_hash(link, 3)

    def test_reject_wrong_codebook_before_opening_shards(self):
        lock = json.loads(LOCK.read_text())
        source = next(x for x in lock["files"] if x["path"] == SHARD)
        identity = dict(format=FORMAT, source=lock["revision"], source_shard_sha256=source["sha256"])
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p/"checkpoint.json").write_text(json.dumps(dict(identity=identity, experts={"codebook_id":0})))
            with self.assertRaisesRegex(ValueError, "expert encoding"):
                validate_files(p)
