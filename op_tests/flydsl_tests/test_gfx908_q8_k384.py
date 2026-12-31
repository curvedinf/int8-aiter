# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Unit tests for the gfx908 dense Q8_0 K=384 single-row projection."""

from __future__ import annotations

import unittest

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - torch is required by the kernel
    torch = None


def _available():
    if torch is None or not torch.cuda.is_available():
        return False
    try:
        import flydsl  # noqa: F401
    except ImportError:
        return False
    return True


K = 384
BLOCKS = K // 32
ROW_BYTES = BLOCKS * 34


def _reference(x, weights, scales, codes):
    """Bitwise reference for the portable fallback reduction order."""
    n = weights.shape[0]
    out = np.zeros(n, dtype=np.float32)
    lanes = np.arange(64)
    for row in range(n):
        laneval = np.zeros(64, dtype=np.float32)
        for lane in range(BLOCKS):
            scale = np.float32(scales[row, lane])
            x0 = x[lane * 32 : lane * 32 + 16]
            x1 = x[lane * 32 + 16 : (lane + 1) * 32]
            c0 = codes[row, lane, :16].astype(np.float32)
            c1 = codes[row, lane, 16:].astype(np.float32)
            d0 = np.float32(x0 * c0)
            d1 = np.float32(x1 * c1)
            pair = np.float32(d0 + d1)
            scaled = np.float32(pair * scale)
            total = np.float32(np.float32(0.0) + scaled)
            acc = np.float32(0.0)
            for i in range(16):
                acc = np.float32(acc + total[i])
            laneval[lane] = acc
        vals = laneval.copy()
        for distance in (1, 2, 4, 8, 16, 32):
            vals = np.float32(vals + vals[lanes ^ distance])
        out[row] = vals[0]
    return out


@unittest.skipUnless(_available(), "requires ROCm, torch and FlyDSL")
class Gfx908Q8K384Test(unittest.TestCase):
    def setUp(self):
        from aiter.ops.flydsl.kernels.gfx908_q8_k384 import launch_k384

        self.launch = launch_k384

    def _make(self, n, seed):
        rng = np.random.default_rng(seed)
        x = rng.standard_normal(K).astype(np.float32)
        scales = rng.uniform(0.001, 0.5, size=(n, BLOCKS)).astype(np.float16)
        codes = rng.integers(-127, 128, size=(n, BLOCKS, 32), dtype=np.int8)
        weights = np.zeros((n, ROW_BYTES), dtype=np.uint8)
        for row in range(n):
            for b in range(BLOCKS):
                scale = np.array([scales[row, b]], dtype=np.float16)
                weights[row, b * 34 : b * 34 + 2] = scale.view(np.uint8)
                weights[row, b * 34 + 2 : b * 34 + 34] = codes[row, b].view(np.uint8)
        return x, weights, scales, codes

    def _run(self, x, weights, count_value=1):
        device = torch.device("cuda")
        n = len(weights)
        count = torch.zeros(3, dtype=torch.int32, device=device)
        count[0] = count_value
        xt = torch.from_numpy(x).to(device)
        wt = torch.from_numpy(weights.reshape(-1)).to(device)
        out = torch.full((n,), -77.0, dtype=torch.float32, device=device)
        self.launch(count, xt, wt, out, n)
        torch.cuda.synchronize()
        return out.cpu().numpy()

    def _check(self, n, seed):
        x, weights, scales, codes = self._make(n, seed)
        got = self._run(x, weights)
        expected = _reference(x, weights, scales, codes)
        np.testing.assert_array_equal(got.view(np.uint32), expected.view(np.uint32))

    def test_bitwise_shapes(self):
        for index, n in enumerate((1, 5, 17, 256, 3072)):
            with self.subTest(n=n):
                self._check(n, 100 + index)

    def test_inactive_row_preserves_output(self):
        x, weights, _, _ = self._make(17, 7)
        got = self._run(x, weights, count_value=0)
        np.testing.assert_array_equal(got, np.full((17,), -77.0, dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
