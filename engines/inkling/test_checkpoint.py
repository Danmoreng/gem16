import unittest

import numpy as np

from engines.inkling.checkpoint import dequantize, visits
from engines.inkling.k3_pilot import expert_output


class InklingTest(unittest.TestCase):
    def test_source_nibbles_scales_and_outer_multiplier(self):
        codes = np.full((1, 16), 0xA7, np.uint8)
        scales = np.array([[0x38, 0x40]], np.uint8)
        actual = dequantize(codes, scales, (6.0, 4.0))
        np.testing.assert_array_equal(actual, [[9.0, -1.5]*8 + [18.0, -3.0]*8])
        with self.assertRaises(ValueError):
            dequantize(codes, scales, (6.0, 0.0))

    def test_mxfp8_scale_and_invalid_codes(self):
        codes = np.full((1, 32), 0xB8, np.uint8)
        scales = np.array([[126]], np.uint8)
        np.testing.assert_array_equal(dequantize(codes, scales), np.full((1, 32), -0.5))
        with self.assertRaises(ValueError):
            dequantize(codes, np.array([[255]], np.uint8))
        codes[0, 0] = 0x7F
        with self.assertRaises(ValueError):
            dequantize(codes, scales)

    def test_visit_ownership_and_attention(self):
        schedule = visits(dict(loop_config=dict(core_start=6, core_end=18, num_passes=3),
                               num_hidden_layers=24, local_layer_ids=[i for i in range(24) if i % 6 != 5]))
        self.assertEqual([v["physical"] for v in schedule], [*range(6), *list(range(6,18))*3, *range(18,24)])
        self.assertEqual([v["slot"] for v in schedule], list(range(48)))
        self.assertEqual([v["core_pass"] for v in schedule if v["physical"] == 6], [0,1,2])
        self.assertEqual(sum(v["local"] for v in schedule), 40)

    def test_softcaps_and_original_gate_sigmoid(self):
        gate_up = np.array([[-9., 40.]])
        expected = 4*np.tanh(-9/4)/(1+np.exp(9))*25*np.tanh(40/25)
        self.assertAlmostEqual(expert_output(np.ones((1, 1)), gate_up, np.ones((1, 1))).item(), expected)
