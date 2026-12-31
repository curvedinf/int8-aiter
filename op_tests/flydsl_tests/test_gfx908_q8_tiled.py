# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Unit tests for the gfx908 tiled Q8_0 single-row projection."""

from __future__ import annotations

import ctypes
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


_LIBM = ctypes.CDLL("libm.so.6")
_LIBM.fmaf.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float]
_LIBM.fmaf.restype = ctypes.c_float


def _fma(a, b, c):
    return np.float32(_LIBM.fmaf(float(a), float(b), float(c)))


def _reference(x, weights, scales, codes, K, N):
    blocks = K // 32
    tiles = (blocks + 31) // 32
    out = np.zeros(N, dtype=np.float32)
    lanes = np.arange(64)
    for col in range(N):
        accs = np.zeros(256, dtype=np.float32)
        for tid in range(256):
            b0 = tid >> 3
            j = tid & 7
            acc = np.float32(0.0)
            for tile in range(tiles):
                b = tile * 32 + b0
                if b < blocks:
                    xx = x[tile * 1024 + tid * 4 : tile * 1024 + tid * 4 + 4]
                    codes_b = codes[col, b, j * 4 : j * 4 + 4].astype(np.float32)
                    scale = np.float32(scales[col, b])
                    p = np.float32(xx[0] * codes_b[0])
                    p = _fma(xx[1], codes_b[1], p)
                    p = _fma(xx[2], codes_b[2], p)
                    p = _fma(xx[3], codes_b[3], p)
                    q = np.float32(p * scale)
                else:
                    q = np.float32(0.0)
                acc = np.float32(acc + q)
            accs[tid] = acc
        partials = np.zeros(64, dtype=np.float32)
        for lane in range(64):
            a = np.float32(0.0)
            for j in range(4):
                a = np.float32(a + accs[lane + j * 64])
            partials[lane] = a
        vals = partials.copy()
        for distance in (1, 2, 4, 8, 16, 32):
            vals = np.float32(vals + vals[lanes ^ distance])
        out[col] = vals[0]
    return out


@unittest.skipUnless(_available(), "requires ROCm, torch and FlyDSL")
class Gfx908Q8TiledTest(unittest.TestCase):
    def setUp(self):
        from aiter.ops.flydsl.kernels.gfx908_q8_tiled import launch_q8_tiled

        self.launch = launch_q8_tiled

    def _make(self, K, n, seed):
        rng = np.random.default_rng(seed)
        blocks = K // 32
        x = rng.standard_normal(K).astype(np.float32)
        scales = rng.uniform(0.001, 0.5, size=(n, blocks)).astype(np.float16)
        codes = rng.integers(-127, 128, size=(n, blocks, 32), dtype=np.int8)
        weights = np.zeros((n, blocks * 34), dtype=np.uint8)
        for row in range(n):
            for b in range(blocks):
                scale = np.array([scales[row, b]], dtype=np.float16)
                weights[row, b * 34 : b * 34 + 2] = scale.view(np.uint8)
                weights[row, b * 34 + 2 : b * 34 + 34] = codes[row, b].view(np.uint8)
        return x, weights, scales, codes

    def _run(self, x, weights, K, count_value=1):
        device = torch.device("cuda")
        n = len(weights)
        count = torch.zeros(3, dtype=torch.int32, device=device)
        count[0] = count_value
        xt = torch.from_numpy(x).to(device)
        wt = torch.from_numpy(weights.reshape(-1)).to(device)
        out = torch.full((n,), -77.0, dtype=torch.float32, device=device)
        self.launch(count, xt, wt, out, K, n)
        torch.cuda.synchronize()
        return out.cpu().numpy()

    def _check(self, K, n, seed):
        x, weights, scales, codes = self._make(K, n, seed)
        got = self._run(x, weights, K)
        expected = _reference(x, weights, scales, codes, K, n)
        np.testing.assert_array_equal(got.view(np.uint32), expected.view(np.uint32))

    def test_bitwise_shapes(self):
        tests = ((768, 5), (1024, 7), (1536, 3), (4096, 3), (12288, 2))
        for index, (K, n) in enumerate(tests):
            with self.subTest(K=K, n=n):
                self._check(K, n, 200 + index)

    def test_inactive_row_preserves_output(self):
        x, weights, _, _ = self._make(1024, 5, 9)
        got = self._run(x, weights, 1024, count_value=0)
        np.testing.assert_array_equal(got, np.full((5,), -77.0, dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
