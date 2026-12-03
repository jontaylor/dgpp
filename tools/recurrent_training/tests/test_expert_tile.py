"""Verify that packing preserves token ownership, expert ownership and routing-slot order."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mlx.core as mx
import numpy as np
from expert_activation_tape import slot_layout


class NativeOrder:
    @staticmethod
    def _prep_indices(ids):
        k = ids.shape[1]
        valid = ids >= 0
        flat = mx.maximum(ids, 0).astype(mx.uint32).reshape(-1)
        sort = mx.argsort(flat)
        return flat[sort], sort // k, sort, mx.argsort(sort), valid


class ExpertTiles(unittest.TestCase):
    def test_restore(self):
        mx.set_default_device(mx.cpu)
        rng = np.random.default_rng(8291)
        for n, experts in ((1, 384), (7, 8), (161, 32), (594, 242), (1024, 384)):
            ids = rng.integers(-1, experts, (n, 6), dtype=np.int32)
            for maximum in (1, 2, 4, 8, 16):
                lay = slot_layout(NativeOrder, mx.array(ids), maximum)
                slots = np.asarray(lay.slots)
                restore = np.asarray(lay.restore)
                self.assertTrue(np.array_equal(slots[restore], np.arange(ids.size)))
                self.assertTrue(
                    np.array_equal(
                        np.asarray(lay.tokens)[restore], np.arange(ids.size) // 6
                    )
                )
                self.assertTrue(
                    np.array_equal(
                        np.repeat(np.asarray(lay.experts), lay.width)[restore],
                        np.maximum(ids.ravel(), 0),
                    )
                )
                self.assertTrue(np.array_equal(np.asarray(lay.valid), ids >= 0))
                self.assertGreaterEqual(ids.size / slots.size, 0.5)


if __name__ == "__main__":
    unittest.main()
