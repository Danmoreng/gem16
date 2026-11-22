"""Host checks for the optional Inkling teacher-forcing environment."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from engines.inkling.calibrated_compare import CALIBRATION, HOLDOUT, score
from engines.inkling.checkpoint import dequantize
from engines.inkling.reference_experts import blocked_scales, pack_input
from engines.inkling.replay_calibrated import checked_bytes


class CalibratedReferenceTest(unittest.TestCase):
    def test_block_scale_addresses_and_zero_padding(self):
        scale = torch.arange(131 * 9).to(torch.uint8).view(131, 9)
        expected = torch.zeros(256 * 12, dtype=torch.uint8)
        for r in range(scale.size(0)):
            for c in range(scale.size(1)):
                offset = ((r // 128) * 3 + c // 4) * 512
                offset += r % 32 * 16 + (r // 32) % 4 * 4 + c % 4
                expected[offset] = scale[r, c]
        self.assertTrue(torch.equal(expected, blocked_scales(scale)))

    def test_packed_activation_bytes_match_dense_control(self):
        generator = torch.Generator().manual_seed(419)
        rows = torch.randn((4, 256), generator=generator).bfloat16()
        rows[0].zero_()
        for nvfp4 in (True, False):
            codes, scales, outer, inner = pack_input(rows, nvfp4)
            for r in range(len(rows)):
                # Unpack the bytes through the independent checkpoint reader.
                decoded = dequantize(codes[r:r+1].view(torch.uint8).numpy(),
                                     scales[r:r+1].view(torch.uint8).numpy(),
                                     (1.0, 1.0) if nvfp4 else None)
                np.testing.assert_array_equal(decoded, inner[r:r+1].numpy())
            self.assertTrue(torch.isfinite(inner * outer).all())

    def test_nvfp4_scale_choice_near_rounding_boundary(self):
        # The original SGLang SM120 kernel selects scale byte 112 at row amax 3.5.
        x = torch.zeros(1, 32, dtype=torch.bfloat16)
        x[0, :16] = torch.tensor([1.6015625, .396484375, -.5703125, -.423828125,
                                  .7578125, .71875, -1.28125, .78125, 1.5625, -.9296875,
                                  .123046875, .1357421875, -.95703125, .15234375, -.369140625, -1.859375])
        x[0, 16] = 3.5
        codes, scales, _, _ = pack_input(x, True)
        self.assertEqual(int(scales.view(torch.uint8)[0, 0]), 112)
        self.assertEqual(codes.view(torch.uint8)[0, :8].tolist(), [55, 188, 69, 94, 215, 17, 29, 251])

    def test_next_token_scores_and_disjoint_sources(self):
        self.assertFalse(set(CALIBRATION) & set(HOLDOUT))
        reference = torch.tensor([[4., 1.], [0., 3.]])
        labels = torch.tensor([1, 0])
        same = score(reference, reference, labels)
        self.assertEqual(same["tokens"], 2)
        self.assertEqual(same["same"], 2)
        self.assertEqual(same["ref_correct"], 0)
        self.assertEqual(same["kl"], 0.)
        self.assertAlmostEqual(same["nll"], 2 * float(np.logaddexp(3, 0)), places=5)
        flipped = score(reference, reference.flip(-1), labels)
        self.assertEqual(flipped["same"], 0)
        self.assertEqual(flipped["correct"], 2)
        self.assertGreater(flipped["kl"], 0)
        self.assertLess(flipped["nll"], same["nll"])

    def test_replay_checks_payload_integrity(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "expert.k3"
            path.write_bytes(b"abc")
            digest = hashlib.sha256(b"abc").hexdigest()
            self.assertEqual(checked_bytes(path, 3, digest), b"abc")
            with self.assertRaises(ValueError):
                checked_bytes(path, 2, digest)
            path.write_bytes(b"xyz")
            with self.assertRaises(ValueError):
                checked_bytes(path, 3, digest)
